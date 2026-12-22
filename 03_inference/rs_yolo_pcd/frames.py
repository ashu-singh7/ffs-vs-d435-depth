"""Camera-independent frame data: intrinsics, and saving / loading RGB-D frames.

Nothing here needs pyrealsense2, so saved frames can be processed offline.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    """Pinhole intrinsics of the colour stream (depth is aligned to it)."""
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float

    @classmethod
    def from_rs(cls, rs_intrinsics) -> "Intrinsics":
        i = rs_intrinsics
        return cls(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)

    def project(self, point_m):
        """3D camera-frame point (metres) -> integer pixel (u, v)."""
        x, y, z = point_m
        return int(round(self.fx * x / z + self.ppx)), int(round(self.fy * y / z + self.ppy))


@dataclass
class StereoCalib:
    """The rectified IR pair: left-IR intrinsics, baseline, and left-IR -> colour transform.

    A point p in the left-IR frame is R @ p + t in the colour frame (metres).
    """
    ir: Intrinsics
    baseline: float               # metres between the IR cameras
    R: list                       # 3x3, row-major
    t: list                       # 3

    def to_dict(self):
        return {"ir": asdict(self.ir), "baseline": self.baseline, "R": self.R, "t": self.t}

    @classmethod
    def from_dict(cls, d) -> "StereoCalib":
        return cls(Intrinsics(**d["ir"]), d["baseline"], d["R"], d["t"])


def save_frame(stem, color_rgb, depth_image, intrinsics: Intrinsics, depth_scale,
               color_dir: Path, depth_dir: Path, ir_pair=None, stereo: StereoCalib | None = None):
    """Write <color_dir>/<stem>.png, <depth_dir>/<stem>_depth.png (uint16) and <stem>.json.

    With ir_pair=(left, right) and stereo, also <stem>_ir_left.png / _ir_right.png and
    the calibration, so the frame can be replayed with stereo depth.
    """
    color_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(color_dir / f"{stem}.png"), cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(depth_dir / f"{stem}_depth.png"), depth_image)
    meta = {"depth_scale": float(depth_scale), "intrinsics": asdict(intrinsics)}
    if ir_pair is not None and stereo is not None:
        cv2.imwrite(str(depth_dir / f"{stem}_ir_left.png"), ir_pair[0])
        cv2.imwrite(str(depth_dir / f"{stem}_ir_right.png"), ir_pair[1])
        meta["stereo"] = stereo.to_dict()
    (depth_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_stereo(color_path: Path, depth_dir: Path):
    """Load the IR pair saved with a frame. Returns (ir_left, ir_right, StereoCalib)."""
    meta = json.loads((depth_dir / f"{color_path.stem}.json").read_text(encoding="utf-8"))
    paths = [depth_dir / f"{color_path.stem}_ir_{side}.png" for side in ("left", "right")]
    if "stereo" not in meta or not all(p.is_file() for p in paths):
        raise FileNotFoundError(f"no IR pair saved for {color_path.name} (capture it with ir_streams: true)")
    left, right = (cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE) for p in paths)
    return left, right, StereoCalib.from_dict(meta["stereo"])


def load_frame(color_path: Path, depth_dir: Path):
    """Load a frame saved by save_frame. Returns (color_rgb, depth_uint16, intrinsics, depth_scale)."""
    depth_path = depth_dir / f"{color_path.stem}_depth.png"
    meta_path = depth_dir / f"{color_path.stem}.json"
    if not depth_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"no depth for {color_path.name}: expected {depth_path.name} and {meta_path.name} "
            f"in {depth_dir} (only frames saved by capture.py have depth)"
        )
    # Decode directly rather than via cv2.imread: ultralytics patches imread and
    # returns single-channel images as (H, W, 1), which breaks the deprojection.
    color_bgr = cv2.imdecode(np.fromfile(color_path, np.uint8), cv2.IMREAD_COLOR)
    depth = cv2.imdecode(np.fromfile(depth_path, np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f"{depth_path} is not a 16-bit depth image")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    intrinsics = Intrinsics(**meta["intrinsics"])
    return cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB), depth, intrinsics, meta["depth_scale"]
