"""Stages 2-5 on one RGB-D frame: detect -> per-object cloud -> plane -> pose.

No camera or window code here, so the same function serves the live loop and
offline replay of saved frames.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config
from .detector import Detector
from .frames import Intrinsics
from .geometry import euler_from_R, fit_plane, pose_from_plane
from .pointcloud import extract_object_pointcloud, support_plane


@dataclass
class ObjectPose:
    index: int
    label: str
    confidence: float
    centroid: np.ndarray          # metres, raw camera frame
    R: np.ndarray                 # columns = object X, Y, Z axes in the camera frame
    n_points: int
    plane_inlier_ratio: float
    cloud: object                 # open3d PointCloud, raw camera frame
    inliers: list
    support_tilt: float | None = None   # deg between object surface and the surface it rests on

    def to_dict(self):
        rx, ry, rz = (math.degrees(a) for a in euler_from_R(self.R))
        return {
            "index": self.index,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "position_mm": [round(v * 1000.0, 1) for v in self.centroid],
            "euler_xyz_deg": [round(rx, 2), round(ry, 2), round(rz, 2)],
            "rotation_matrix": np.round(self.R, 6).tolist(),
            "normal": np.round(self.R[:, 2], 6).tolist(),
            "n_points": self.n_points,
            "plane_inlier_ratio": round(self.plane_inlier_ratio, 3),
            "tilt_to_support_deg": None if self.support_tilt is None else round(self.support_tilt, 2),
        }

    def summary(self):
        d = self.to_dict()
        x, y, z = d["position_mm"]
        rx, ry, rz = d["euler_xyz_deg"]
        tilt = "no surface" if self.support_tilt is None else f"{self.support_tilt:4.1f} deg"
        return (f"{self.label:<8s} conf {self.confidence:.2f} | "
                f"pos ({x:7.1f}, {y:7.1f}, {z:7.1f}) mm | "
                f"rot ({rx:7.2f}, {ry:7.2f}, {rz:7.2f}) deg | tilt vs surface {tilt} | "
                f"{self.n_points} pts, {self.plane_inlier_ratio:.0%} on plane")


def estimate_poses(detector: Detector, depth_image, color_image, intr: Intrinsics, depth_scale, cfg: Config):
    """Return (yolo_result, [ObjectPose]) for one aligned RGB-D frame."""
    result = detector.predict(color_image)
    height, width = depth_image.shape[:2]
    poses = []
    masks = detector.masks_to_full_res(result, width, height)
    all_objects = np.any([m for _, m in masks], axis=0) if masks else None
    for index, mask in masks:
        label, confidence = detector.describe(result, index)
        cloud = extract_object_pointcloud(mask, depth_image, color_image, intr, depth_scale, cfg)
        if cloud is None:
            print(f"[{label} #{index}] too few valid depth points, skipping")
            continue

        # Drop points within support_cut of the surface the object rests on: table
        # pixels inside the mask and smeared edges, which tilt the fitted plane.
        support = support_plane(mask, depth_image, intr, depth_scale, cfg, other_objects=all_objects)
        if support is not None and cfg.support_cut > 0:
            n_s, d_s = support
            heights = np.abs(np.asarray(cloud.points) @ n_s + d_s)
            keep = np.flatnonzero(heights > cfg.support_cut)
            if len(keep) >= cfg.min_object_points:      # otherwise keep all points (thin object)
                cloud = cloud.select_by_index(keep)

        try:
            _, normal, inliers = fit_plane(cloud, cfg)
        except Exception as e:
            print(f"[{label} #{index}] plane fit failed: {e}")
            continue
        points = np.asarray(cloud.points)
        centroid, R = pose_from_plane(points[inliers], normal)
        tilt = None if support is None else \
            math.degrees(math.acos(min(1.0, abs(float(R[:, 2] @ support[0])))))
        poses.append(ObjectPose(index, label, confidence, centroid, R, len(points),
                                len(inliers) / len(points), cloud, inliers, tilt))
    return result, poses


def draw_poses(image_bgr, poses, intr: Intrinsics, axis_length):
    """Draw each object's X (red), Y (green), Z (blue) axes and depth onto the image."""
    for pose in poses:
        origin = intr.project(pose.centroid)
        for axis, color in zip(range(3), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
            tip = intr.project(pose.centroid + pose.R[:, axis] * axis_length)
            cv2.arrowedLine(image_bgr, origin, tip, color, 2, tipLength=0.2)
        cv2.putText(image_bgr, f"{pose.label} z={pose.centroid[2] * 1000:.0f}mm",
                    (origin[0] + 6, origin[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return image_bgr
