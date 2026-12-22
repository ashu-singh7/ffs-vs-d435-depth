"""Compare RealSense hardware depth with Fast-FoundationStereo depth on the same frames.

    python tools/compare_depth.py --frames 5          # live camera, 5 snapshots
    python tools/compare_depth.py --offline           # every capture saved with an IR pair
    python tools/compare_depth.py --offline 01_labelling/data/images/<stem>.png

Per frame and depth source it reports:
    fill      share of each object's mask that has a depth value
    plane     RMS distance (mm) of the largest background plane's points to that
              plane - lower means flatter, less noisy depth
    pose      each object's position and plane normal (same code as pose.py)
Over several frames: position spread (std, mm) and normal wobble (max deviation
from the mean, degrees) per object. Images go to 03_inference/outputs/compare/.

Fast-FoundationStereo is research-only (NVIDIA License 3.3).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_inference"))
from project import load_project  # noqa: E402
from rs_yolo_pcd.config import Config  # noqa: E402

SOURCES = ("realsense", "ffs")


def background_plane_rms(depth, scale, intr, masks, max_points=60000):
    """RMS (mm) of the largest plane outside the object masks, and its inlier share."""
    import open3d as o3d
    keep = depth > 0
    for m in masks:
        keep &= ~m
    v, u = np.nonzero(keep)
    if v.size < 1000:
        return float("nan"), 0.0
    pick = np.random.default_rng(0).choice(v.size, min(max_points, v.size), replace=False)
    v, u = v[pick], u[pick]
    z = depth[v, u] * scale
    pts = np.column_stack([(u - intr.ppx) / intr.fx * z, (v - intr.ppy) / intr.fy * z, z])
    (a, b, c, d), inliers = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).segment_plane(0.01, 3, 1000)
    res = (pts[inliers] @ np.array([a, b, c]) + d) / np.linalg.norm([a, b, c])
    return float(np.sqrt(np.mean(res ** 2)) * 1000), len(inliers) / len(pts)


def colorize(depth_mm, lo, hi):
    vis = cv2.applyColorMap(np.clip((depth_mm - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8),
                            cv2.COLORMAP_TURBO)
    vis[depth_mm <= 0] = 0
    return vis


def live_frames(cfg, n):
    from rs_yolo_pcd.camera import RealSenseCamera
    camera = RealSenseCamera(cfg)
    try:
        for _ in range(30):                      # let exposure settle
            camera.read_stereo()
        for k in range(n):
            f = camera.read_stereo()
            while f is None:
                f = camera.read_stereo()
            yield (f"live_{k}", f.color, f.depth, camera.depth_scale, camera.intrinsics,
                   f.ir_left, f.ir_right, camera.stereo)
            time.sleep(0.3)
    finally:
        camera.stop()


def saved_frames(paths, depth_dir):
    from rs_yolo_pcd.frames import load_frame, load_stereo
    for p in paths:
        try:
            color, depth, intr, scale = load_frame(p, depth_dir)
            left, right, calib = load_stereo(p, depth_dir)
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {e}")
            continue
        yield p.stem, color, depth, scale, intr, left, right, calib


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=5, help="live: number of snapshots")
    parser.add_argument("--offline", nargs="*", metavar="IMAGE", help="use saved captures instead of the camera")
    parser.add_argument("--config", type=Path, default=ROOT / "03_inference" / "pose_config.yaml")
    args = parser.parse_args()

    project = load_project()
    cfg = Config.load(args.config)
    from rs_yolo_pcd.detector import Detector
    from rs_yolo_pcd.estimator import estimate_poses
    from rs_yolo_pcd.stereo import StereoDepth

    detector, stereo = Detector(cfg), StereoDepth(cfg)
    out_dir = project.outputs_dir / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.offline is not None:
        paths = [Path(p) for p in args.offline] or sorted(
            project.images_dir / f"{p.stem.removesuffix('_ir_left')}.png" for p in project.depth_dir.glob("*_ir_left.png"))
        frames = saved_frames(paths, project.depth_dir)
    else:
        frames = live_frames(cfg, args.frames)

    tracks = {s: {} for s in SOURCES}            # source -> label -> [(centroid mm, normal)]
    for name, color, hw_depth, hw_scale, intr, left, right, calib in frames:
        t0 = time.time()
        ffs_depth = stereo.depth_in_color(left, right, calib, intr)
        ffs_time = time.time() - t0
        depths = {"realsense": (hw_depth, hw_scale), "ffs": (ffs_depth, 0.001)}

        result = detector.predict(color)
        masks = detector.masks_to_full_res(result, intr.width, intr.height)
        print(f"\n=== {name}  ({len(masks)} object(s); stereo depth {ffs_time:.2f}s)")
        for source, (depth, scale) in depths.items():
            rms, share = background_plane_rms(depth, scale, intr, [m for _, m in masks])
            fills = ", ".join(f"{detector.describe(result, i)[0]} {np.mean(depth[m] > 0):.0%}" for i, m in masks)
            print(f"  {source:9s} valid {np.mean(depth > 0):5.1%} | background plane RMS {rms:5.2f} mm "
                  f"({share:.0%} of points) | mask fill: {fills or '-'}")
            _, poses = estimate_poses(detector, depth, color, intr, scale, cfg)
            for p in poses:
                d = p.to_dict()
                print(f"      {p.label:8s} pos {tuple(d['position_mm'])} mm, normal {tuple(np.round(p.R[:, 2], 3))}, "
                      f"{p.plane_inlier_ratio:.0%} on plane")
                tracks[source].setdefault(p.label, []).append((p.centroid * 1000, p.R[:, 2]))

        mm = [d.astype(np.float64) * s * 1000 for d, s in depths.values()]
        valid = np.concatenate([m[m > 0] for m in mm])
        lo, hi = np.percentile(valid, [2, 98]) if valid.size else (0, 1)
        panel = np.hstack([result.plot()] + [colorize(m, lo, hi) for m in mm])
        for x, text in zip((10, intr.width + 10, 2 * intr.width + 10), ("detections", "RealSense", "FFS")):
            cv2.putText(panel, text, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"{name}_compare.jpg"), panel)

    print("\n=== stability over frames (objects found in >= 2 frames)")
    for source in SOURCES:
        for label, rows in sorted(tracks[source].items()):
            cen = np.array([r[0] for r in rows])
            near = np.linalg.norm(cen - np.median(cen, axis=0), axis=1) < 50   # ignore detections elsewhere
            if near.sum() < 2:
                continue
            cen = cen[near]
            normals = np.array([r[1] for r, k in zip(rows, near) if k])
            mean_n = normals.mean(axis=0)
            mean_n /= np.linalg.norm(mean_n)
            wobble = np.degrees(np.arccos(np.clip(normals @ mean_n, -1, 1))).max()
            print(f"  {source:9s} {label:8s} {near.sum()} frames | position std {np.round(cen.std(axis=0), 1)} mm "
                  f"| normal wobble {wobble:4.1f} deg")
    print(f"\nImages: {out_dir}")


if __name__ == "__main__":
    main()
