"""Stage 2b - score a trained model on the validation split.

    python validate.py                          # models/best.pt
    python validate.py --model runs/seg/weights/best.pt
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import load_project  # noqa: E402


def main():
    project = load_project()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=project.model, type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--device", default=None, help="GPU index or 'cpu' (default: auto)")
    args = parser.parse_args()

    data_yaml = project.dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        sys.exit(f"No dataset at {data_yaml}. Run 01_labelling/build_dataset.py first.")

    model = YOLO(str(args.model))
    metrics = model.val(data=str(data_yaml), split=args.split, device=args.device,
                        project=str(project.runs_dir), name="val", exist_ok=True)

    print(f"\n{args.model}  ({args.split} split)")
    print(f"  box  mAP50 {metrics.box.map50:.3f}   mAP50-95 {metrics.box.map:.3f}")
    if hasattr(metrics, "seg"):
        print(f"  mask mAP50 {metrics.seg.map50:.3f}   mAP50-95 {metrics.seg.map:.3f}")


if __name__ == "__main__":
    main()
