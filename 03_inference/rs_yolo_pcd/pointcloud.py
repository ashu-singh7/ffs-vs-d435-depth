"""Stage 3/4 - Point cloud construction (full scene) and masked-object extraction."""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .config import Config
from .frames import Intrinsics


def build_scene_pointcloud(depth_image, color_image, intr: Intrinsics, depth_scale, cfg: Config):
    """Deproject the full frame into an Open3D point cloud (display frame, for context)."""
    o3d_depth = o3d.geometry.Image(depth_image)
    o3d_color = o3d.geometry.Image(np.ascontiguousarray(color_image))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d_color, o3d_depth,
        depth_scale=1.0 / depth_scale,
        convert_rgb_to_intensity=False,
    )
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(
        intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy,
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intr)
    pcd.transform(cfg.flip_transform)
    return pcd


def extract_object_pointcloud(mask_bool, depth_image, color_image, intr: Intrinsics, depth_scale, cfg: Config):
    """
    Back-project only the pixels inside a YOLO mask into a 3D point cloud.

    Pinhole back-projection, vectorised over all mask pixels. This matches
    rs2_deproject_pixel_to_point for the D4xx colour stream, whose distortion
    coefficients are zero. Returns an Open3D PointCloud in the RAW (unflipped)
    camera frame, in metres, or None if too sparse.
    """
    vs, us = np.nonzero(mask_bool)                     # v = row, u = column
    z = depth_image[vs, us].astype(np.float64) * depth_scale
    valid = z > 0
    us, vs, z = us[valid], vs[valid], z[valid]
    if z.size < cfg.min_object_points:
        return None

    points = np.column_stack([
        (us - intr.ppx) / intr.fx * z,
        (vs - intr.ppy) / intr.fy * z,
        z,
    ])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(color_image[vs, us] / 255.0)

    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.sor_std_ratio
    )
    if len(pcd.points) < cfg.min_object_points:
        return None
    return pcd


def support_plane(mask_bool, depth_image, intr: Intrinsics, depth_scale, cfg: Config, other_objects=None):
    """Plane of the surface the object rests on, from a ring of pixels around its mask.

    other_objects: boolean mask of every detected object; their pixels (plus a small
    margin) are left out of the ring, so a neighbouring object is not taken for table.
    Returns (unit normal, offset) with normal . p + offset = 0 (metres, raw camera
    frame), or None if the ring has too little depth or is not mostly one plane.
    """
    mask = mask_bool.astype(np.uint8)
    ring = (cv2.dilate(mask, np.ones((31, 31), np.uint8)) > 0) & \
           ~(cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0) & (depth_image > 0)
    if other_objects is not None:
        ring &= ~(cv2.dilate(other_objects.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    vs, us = np.nonzero(ring)
    if vs.size < 200:
        return None
    z = depth_image[vs, us].astype(np.float64) * depth_scale
    points = np.column_stack([(us - intr.ppx) / intr.fx * z, (vs - intr.ppy) / intr.fy * z, z])
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    (a, b, c, d), inliers = pcd.segment_plane(distance_threshold=cfg.plane_dist_threshold,
                                              ransac_n=3, num_iterations=2000)
    if len(inliers) < 0.5 * len(points):
        return None
    norm = np.linalg.norm([a, b, c])
    return np.array([a, b, c]) / norm, d / norm


def save_object_ply(object_pcd, name, timestamp, cfg: Config):
    """Write an object cloud to <ply_output_dir>/<name>_<timestamp>.ply.

    The cloud must be in the RAW camera frame (pass it before the display flip).
    """
    out_dir = Path(cfg.ply_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{timestamp}.ply"
    o3d.io.write_point_cloud(str(path), object_pcd)
    print(f"[save] wrote {path}")
    return path
