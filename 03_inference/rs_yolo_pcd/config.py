"""Configuration: dataclass with defaults, optionally overridden by a YAML file."""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import yaml

# Relative paths in the config resolve against the YAML file's folder, or
# against 03_inference/ when no file is given.
_DEFAULT_BASE = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # --- Streams (depth and color share resolution so masks line up 1:1) ---
    width: int = 848
    height: int = 480
    fps: int = 30

    # --- Depth sensor manual controls ---
    depth_exposure: float = 8000.0
    depth_gain: float = 16.0

    # --- Color sensor manual controls ---
    color_exposure: float = 550.0
    color_gain: float = 80.0

    # --- YOLO segmentation model (must be a *-seg model to produce masks) ---
    model_path: str = "../models/best.pt"
    conf: float = 0.25                 # minimum detection confidence
    imgsz: Optional[int] = None        # None = the size the model was trained at
    min_object_points: int = 50        # skip objects with fewer 3D points

    # --- Plane fitting (RANSAC) ---
    plane_dist_threshold: float = 0.01   # meters
    plane_ransac_n: int = 3
    plane_iterations: int = 1000
    # Ignore object points within this height of the surface the object rests on
    # (table points inside the mask, smeared edges); 0 = off.
    support_cut: float = 0.003           # meters

    # --- Outlier removal ---
    sor_neighbors: int = 20
    sor_std_ratio: float = 2.0

    # --- Depth used for pose: "realsense" (hardware) or "ffs" (Fast-FoundationStereo) ---
    depth_source: str = "realsense"
    ir_streams: bool = True            # stream the IR pair (needed for ffs and saved by capture.py)
    # Fast-FoundationStereo is research-only (NVIDIA License 3.3); kept outside the project.
    ffs_repo: str = "D:/VS/P12_FastFoundationStereo"
    ffs_checkpoint: str = "D:/VS/P12_FastFoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth"
    ffs_valid_iters: int = 8           # refinement iterations (fewer = faster, less accurate)
    ffs_max_disp: int = 192            # enough for objects beyond ~0.1 m on a D435

    # --- Pose drawing: length of the X/Y/Z axes drawn on the image ---
    axis_length: float = 0.05            # meters

    # --- Per-object .ply export (saved in the RAW camera frame) ---
    save_ply: bool = False
    ply_output_dir: str = "outputs/ply"

    # --- Open3D <-> RealSense display flip (Y and Z inverted for VIEWING only) ---
    flip_transform: List[List[float]] = field(default_factory=lambda: [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1],
    ])

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Build a Config, overriding defaults with any keys present in a YAML file."""
        cfg = cls()
        base = _DEFAULT_BASE
        if path is not None:
            path = Path(path)
            if path.exists():
                base = path.resolve().parent
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                valid = {f.name for f in fields(cls)}
                for key, value in data.items():
                    if key in valid:
                        setattr(cfg, key, value)
                    else:
                        print(f"[config] ignoring unknown key '{key}'")
            else:
                print(f"[config] {path} not found, using defaults")
        cfg.model_path = str((base / cfg.model_path).resolve())
        cfg.ply_output_dir = str((base / cfg.ply_output_dir).resolve())
        cfg.ffs_repo = str((base / cfg.ffs_repo).resolve())
        cfg.ffs_checkpoint = str((base / cfg.ffs_checkpoint).resolve())
        if cfg.depth_source not in ("realsense", "ffs"):
            raise SystemExit(f"[config] depth_source must be 'realsense' or 'ffs', got '{cfg.depth_source}'")
        return cfg
