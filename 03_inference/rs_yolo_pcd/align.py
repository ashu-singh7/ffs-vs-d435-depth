"""Reproject a depth map from the left-IR camera into the colour camera.

Stereo depth (and the D435's own depth) is computed in the left-IR frame, while
YOLO masks are in the colour frame. This does what rs.align does, for any depth
map: each IR pixel's footprint is projected into the colour image and filled,
keeping the nearest surface where several points land on one colour pixel.
"""

import numpy as np

from .frames import Intrinsics, StereoCalib


def _project(points, intr: Intrinsics):
    return (intr.fx * points[:, 0] / points[:, 2] + intr.ppx,
            intr.fy * points[:, 1] / points[:, 2] + intr.ppy)


def align_depth_to_color(depth_m, calib: StereoCalib, color: Intrinsics):
    """depth_m: float metres in the left-IR frame (0 = invalid).

    Returns uint16 depth in millimetres in the colour frame (use depth_scale=0.001).
    """
    ir = calib.ir
    R, t = np.asarray(calib.R, dtype=np.float64), np.asarray(calib.t, dtype=np.float64)
    v, u = np.nonzero(depth_m > 0)
    z = depth_m[v, u].astype(np.float64)

    def to_color(du, dv):
        """Colour-image coordinates of IR pixel corner (u+du, v+dv) at depth z."""
        p = np.column_stack([(u + du - ir.ppx) / ir.fx * z, (v + dv - ir.ppy) / ir.fy * z, z])
        q = p @ R.T + t
        return _project(q, color), q[:, 2]

    (u0, v0), zc = to_color(-0.5, -0.5)
    (u1, v1), _ = to_color(0.5, 0.5)
    x0 = np.floor(np.minimum(u0, u1) + 0.5).astype(np.int64)
    x1 = np.floor(np.maximum(u0, u1) + 0.5).astype(np.int64)
    y0 = np.floor(np.minimum(v0, v1) + 0.5).astype(np.int64)
    y1 = np.floor(np.maximum(v0, v1) + 0.5).astype(np.int64)

    out = np.full(color.height * color.width, np.inf)
    span = int(max((x1 - x0).max(initial=0), (y1 - y0).max(initial=0))) + 1
    for dy in range(span):
        for dx in range(span):
            x, y = x0 + dx, y0 + dy
            keep = (x <= x1) & (y <= y1) & (x >= 0) & (y >= 0) & (x < color.width) & (y < color.height) & (zc > 0)
            np.minimum.at(out, y[keep] * color.width + x[keep], zc[keep])   # nearest surface wins

    out[~np.isfinite(out)] = 0
    return np.round(out * 1000.0).clip(0, 65535).astype(np.uint16).reshape(color.height, color.width)
