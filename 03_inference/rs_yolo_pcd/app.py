"""Applications: the live camera loop, and offline replay of saved RGB-D frames."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .config import Config
from .detector import Detector
from .estimator import draw_poses, estimate_poses
from .frames import load_frame, load_stereo
from .pointcloud import build_scene_pointcloud, save_object_ply

FFS_DEPTH_SCALE = 0.001     # stereo depth is reprojected to uint16 millimetres


def _stereo_depth(cfg: Config):
    """The FFS model when depth_source is 'ffs', else None (import kept lazy: needs CUDA torch)."""
    if cfg.depth_source != "ffs":
        return None
    from .stereo import StereoDepth
    print(f"[ffs] loading {cfg.ffs_checkpoint}")
    return StereoDepth(cfg)


def _display_geometries(scene_pcd, poses, cfg: Config):
    """Open3D display copies: scene, plane inliers (red), rest (grey), object axes.

    The Y/Z flip is applied ONLY to these copies; the poses stay in the raw frame.
    """
    geometries = [scene_pcd]
    for pose in poses:
        cloud = o3d.geometry.PointCloud(pose.cloud)
        cloud.transform(cfg.flip_transform)
        inlier_cloud = cloud.select_by_index(pose.inliers)
        inlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
        outlier_cloud = cloud.select_by_index(pose.inliers, invert=True)
        outlier_cloud.paint_uniform_color([0.6, 0.6, 0.6])

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=cfg.axis_length)
        transform = np.eye(4)
        transform[:3, :3] = pose.R
        transform[:3, 3] = pose.centroid
        frame.transform(np.asarray(cfg.flip_transform) @ transform)
        geometries += [c for c in (inlier_cloud, outlier_cloud) if c.has_points()] + [frame]
    return geometries


def _process(detector, depth_image, color_image, intr, depth_scale, cfg, name):
    """Detect + estimate poses, print them, and return (annotated BGR image, poses)."""
    result, poses = estimate_poses(detector, depth_image, color_image, intr, depth_scale, cfg)
    print(f"\n[{name}] {len(result.boxes)} detection(s), {len(poses)} pose(s)")
    for pose in poses:
        print("  " + pose.summary())
        if cfg.save_ply:
            save_object_ply(pose.cloud, f"{name}_{pose.label}_{pose.index}".replace(" ", "_"),
                            time.strftime("%Y%m%d_%H%M%S"), cfg)
    annotated = draw_poses(result.plot(), poses, intr, cfg.axis_length)
    return annotated, poses


def run_live(cfg: Config):
    """Live RealSense loop: 's' = detect + pose on the current frame, 'q' = quit."""
    from .camera import RealSenseCamera   # needs pyrealsense2 + a connected camera

    if cfg.depth_source == "ffs" and not cfg.ir_streams:
        raise SystemExit("[config] depth_source 'ffs' needs ir_streams: true")
    stereo = _stereo_depth(cfg)
    camera = RealSenseCamera(cfg)
    detector = Detector(cfg)
    intr, depth_scale = camera.intrinsics, camera.depth_scale
    frame = None

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="RealSense Point Cloud", width=1280, height=720)
    vis.get_render_option().point_size = 1.0
    vis.get_render_option().background_color = np.asarray([0.1, 0.1, 0.1])
    live_pcd = o3d.geometry.PointCloud()
    vis.add_geometry(live_pcd)
    view_initialized = False
    showing_snapshot = False    # once a result is shown, the 3D view stays on it

    print(f"Ready (pose depth: {cfg.depth_source}). Press 's' to detect, 'q' to quit.")
    try:
        while True:
            if stereo is not None:
                frame = camera.read_stereo()      # keeps the IR pair of this exact moment
                if frame is None:
                    continue
                depth_image, color_image = frame.depth, frame.color
            else:
                depth_image, color_image = camera.read()
                if depth_image is None:
                    continue

            # Live 3D view of the whole scene.
            scene = build_scene_pointcloud(depth_image, color_image, intr, depth_scale, cfg)
            if not showing_snapshot:
                live_pcd.points = scene.points
                live_pcd.colors = scene.colors
                vis.update_geometry(live_pcd)
                if not view_initialized:
                    vis.reset_view_point(True)
                    view_initialized = True
            vis.poll_events()
            vis.update_renderer()

            # 2D previews.
            depth_colormap = cv2.applyColorMap(
                cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
                cv2.COLORMAP_JET,
            )
            cv2.imshow("Color (s=detect, q=quit)", cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))
            cv2.imshow("Depth", depth_colormap)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if stereo is not None:
                    t0 = time.time()
                    pose_depth = stereo.depth_in_color(frame.ir_left, frame.ir_right, camera.stereo, intr)
                    print(f"[ffs] stereo depth in {time.time() - t0:.2f}s")
                    scene = build_scene_pointcloud(pose_depth, color_image, intr, FFS_DEPTH_SCALE, cfg)
                    annotated, poses = _process(detector, pose_depth, color_image, intr,
                                                FFS_DEPTH_SCALE, cfg, "live-ffs")
                else:
                    annotated, poses = _process(detector, depth_image, color_image, intr,
                                                depth_scale, cfg, "live")
                cv2.imshow("Detection + pose", annotated)
                if poses:
                    vis.clear_geometries()
                    for geometry in _display_geometries(scene, poses, cfg):
                        vis.add_geometry(geometry)
                    vis.reset_view_point(True)
                    showing_snapshot = True
            elif key == ord("q"):
                print("Quitting.")
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        vis.destroy_window()


def run_offline(cfg: Config, color_paths, depth_dir: Path, out_dir: Path, show=False):
    """Replay frames saved by capture.py. Writes <stem>_pose.jpg and <stem>_pose.json."""
    stereo = _stereo_depth(cfg)
    detector = Detector(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for color_path in color_paths:
        try:
            color_image, depth_image, intr, depth_scale = load_frame(color_path, depth_dir)
            if stereo is not None:
                ir_left, ir_right, calib = load_stereo(color_path, depth_dir)
                depth_image = stereo.depth_in_color(ir_left, ir_right, calib, intr)
                depth_scale = FFS_DEPTH_SCALE
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {e}")
            failures += 1
            continue

        name = f"{color_path.stem}_ffs" if stereo is not None else color_path.stem
        annotated, poses = _process(detector, depth_image, color_image, intr,
                                    depth_scale, cfg, name)
        cv2.imwrite(str(out_dir / f"{name}_pose.jpg"), annotated)
        (out_dir / f"{name}_pose.json").write_text(
            json.dumps({"image": color_path.name, "depth_source": cfg.depth_source,
                        "objects": [p.to_dict() for p in poses]}, indent=2),
            encoding="utf-8",
        )
        if show:
            cv2.imshow("Detection + pose (any key = next)", annotated)
            scene = build_scene_pointcloud(depth_image, color_image, intr, depth_scale, cfg)
            o3d.visualization.draw_geometries(_display_geometries(scene, poses, cfg),
                                              window_name=f"{color_path.name} (close = next)")
            cv2.waitKey(0)
    if show:
        cv2.destroyAllWindows()
    print(f"\nResults written to {out_dir}")
    return failures
