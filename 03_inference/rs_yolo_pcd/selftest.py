"""Lightweight validation of config + model, without the camera or 3D stack.

Kept in its own module (no open3d / cv2 / pyrealsense2 imports at top level) so
`--self-test` runs in a minimal environment where only ultralytics is installed.
"""

from pathlib import Path

from .config import Config


def self_test(cfg: Config) -> int:
    """Return a process exit code: 0 = all checks passed, 1 = a check failed."""
    print("=== rs-yolo-pcd self-test ===")
    ok = True

    # 1. Config sanity.
    print("[1/3] config")
    if cfg.width <= 0 or cfg.height <= 0 or cfg.fps <= 0:
        print(f"  FAIL: bad stream settings {cfg.width}x{cfg.height}@{cfg.fps}")
        ok = False
    else:
        print(f"  ok: stream {cfg.width}x{cfg.height}@{cfg.fps}")
    if cfg.min_object_points < 1:
        print(f"  FAIL: min_object_points must be >= 1 (got {cfg.min_object_points})")
        ok = False

    # 2. Model file present.
    print("[2/3] model file")
    model_path = Path(cfg.model_path)
    if not model_path.exists():
        print(f"  FAIL: model not found at {model_path}")
        print("        set 'model_path' in pose_config.yaml")
        ok = False
    else:
        print(f"  ok: found {model_path}")

    # 3. Model loads and is a segmentation model.
    print("[3/3] model load + task check")
    if model_path.exists():
        try:
            from ultralytics import YOLO
            model = YOLO(str(model_path))
            task = getattr(model, "task", None)
            if task != "segment":
                print(f"  FAIL: model task is '{task}', need a segmentation (-seg) model")
                ok = False
            else:
                print("  ok: loaded, task == 'segment'")
        except Exception as e:
            print(f"  FAIL: could not load model: {e}")
            ok = False
    else:
        print("  skipped (model file missing)")

    print("=== " + ("PASSED" if ok else "FAILED") + " ===")
    return 0 if ok else 1
