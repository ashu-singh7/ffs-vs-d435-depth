"""Stage 5 - Plane fitting and pose estimation (all in the raw camera frame)."""

import math

import numpy as np

from .config import Config


def fit_plane(object_pcd, cfg: Config):
    """RANSAC plane fit, refined by least squares. Returns (plane_model, unit normal, inlier_indices).

    RANSAC picks its plane from 3 random points, so on small objects the same
    data gave normals up to ~20 deg apart between runs. Refitting through all
    RANSAC inliers (least squares) makes the result depend on every inlier
    rather than on the 3 points drawn.
    """
    plane_model, inliers = object_pcd.segment_plane(
        distance_threshold=cfg.plane_dist_threshold,
        ransac_n=cfg.plane_ransac_n,
        num_iterations=cfg.plane_iterations,
    )
    points = np.asarray(object_pcd.points)[inliers]
    centroid = points.mean(axis=0)
    normal = np.linalg.svd(points - centroid, full_matrices=False)[2][2]   # least-variance direction
    plane_model = [*normal, -float(normal @ centroid)]
    return plane_model, normal, inliers


def pose_from_plane(points, normal):
    """
    Object frame from the plane inlier points (metres, camera frame).

    Origin = centroid of the inliers.
    Z      = plane normal, flipped to face the camera.
    X      = longest in-plane extent of the object (PCA), pointing to image-right.
    Y      = Z x X (right-handed).
    Returns (centroid, R) where R's columns are the X, Y, Z axes.

    X has a 180 degree ambiguity for objects that look the same rotated by
    half a turn; the image-right rule just keeps it consistent between frames.
    """
    centroid = points.mean(axis=0)
    z_axis = normal / np.linalg.norm(normal)
    if np.dot(z_axis, centroid) > 0:          # the camera sits at the origin
        z_axis = -z_axis

    centered = points - centroid
    in_plane = centered - np.outer(centered @ z_axis, z_axis)
    _, _, vt = np.linalg.svd(in_plane, full_matrices=False)
    x_axis = vt[0] - np.dot(vt[0], z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    if x_axis[0] < 0:
        x_axis = -x_axis
    y_axis = np.cross(z_axis, x_axis)
    return centroid, np.column_stack([x_axis, y_axis, z_axis])


def euler_from_R(R):
    """Return (rx, ry, rz) in radians from a rotation matrix (R = Rz @ Ry @ Rx)."""
    rx = math.atan2(R[2, 1], R[2, 2])
    ry = math.atan2(-R[2, 0], math.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))
    rz = math.atan2(R[1, 0], R[0, 0])
    return rx, ry, rz
