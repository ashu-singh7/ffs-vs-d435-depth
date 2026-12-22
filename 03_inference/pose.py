"""Stage 3b - detection + 6-DoF plane pose from RealSense RGB-D.

    python pose.py                               # live camera: 's' = detect, 'q' = quit
    python pose.py --offline                     # every frame saved by capture.py
    python pose.py --offline path/to/20251014_101500.png --show
    python pose.py --self-test                   # check config + model, no camera
    python pose.py --depth-source ffs            # pose from Fast-FoundationStereo depth

Offline mode needs frames captured with 01_labelling/capture.py, which saves
the aligned depth, intrinsics and IR pair next to the colour image. Results
(annotated image with pose axes + JSON) go to outputs/pose/.

--depth-source ffs computes depth from the IR pair with Fast-FoundationStereo
(research use only; needs a CUDA GPU and the checkout set in pose_config.yaml).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_VENV = HERE.parent / ".venv"
if Path(sys.prefix).resolve() != PROJECT_VENV.resolve():
    # Another project's Python (e.g. D:\VS\P1\.venv) lacks this copy's CUDA torch
    # and the Fast-FoundationStereo packages, and fails later with a confusing error.
    sys.exit(f"Wrong Python: {sys.executable}\n"
             f"Run this project with its own venv:\n  {PROJECT_VENV / 'Scripts' / 'python.exe'} pose.py")
sys.path.insert(0, str(HERE.parent))
from project import load_project  # noqa: E402
from rs_yolo_pcd.config import Config  # noqa: E402
from rs_yolo_pcd.selftest import self_test  # noqa: E402


def collect_images(paths, default_dir: Path, depth_dir: Path):
    """Expand files/folders; with no paths, every colour image that has saved depth."""
    if not paths:
        return sorted(default_dir / f"{p.stem.removesuffix('_depth')}.png"
                      for p in depth_dir.glob("*_depth.png"))
    images = []
    for p in map(Path, paths):
        images += sorted(p.glob("*.png")) + sorted(p.glob("*.jpg")) if p.is_dir() else [p]
    return images


def main():
    project = load_project()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=HERE / "pose_config.yaml", type=Path)
    parser.add_argument("--model", help="override model_path from the config")
    parser.add_argument("--offline", nargs="*", metavar="IMAGE",
                        help="replay saved frames instead of using the camera")
    parser.add_argument("--depth-dir", default=project.depth_dir, type=Path)
    parser.add_argument("--show", action="store_true", help="offline: show each result")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--depth-source", choices=["realsense", "ffs"],
                        help="override depth_source from the config")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if args.model:
        cfg.model_path = str(Path(args.model).resolve())
    if args.depth_source:
        cfg.depth_source = args.depth_source

    if args.self_test:
        sys.exit(self_test(cfg))

    if args.offline is not None:
        from rs_yolo_pcd.app import run_offline
        images = collect_images(args.offline, project.images_dir, args.depth_dir)
        if not images:
            sys.exit(f"No saved RGB-D frames found (looked for *_depth.png in {args.depth_dir}).")
        failures = run_offline(cfg, images, args.depth_dir, project.outputs_dir / "pose", args.show)
        sys.exit(1 if failures == len(images) else 0)

    from rs_yolo_pcd.app import run_live
    run_live(cfg)


if __name__ == "__main__":
    main()
