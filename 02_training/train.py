"""Stage 2a - train the YOLO segmentation model on the dataset from stage 1.

    python train.py                       # settings from train.yaml
    python train.py --epochs 50 --promote # override + copy best.pt to models/best.pt
    python train.py --model ../models/best.pt --name finetune   # continue from a trained model

Results go to runs/<name>/ (curves, confusion matrix, weights/best.pt).
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from project import load_project  # noqa: E402


def resolve_model(name: str, pretrained_dir: Path) -> str:
    """Prefer a local copy in models/pretrained; otherwise ultralytics downloads it."""
    path = Path(name)
    if path.is_file():
        return str(path.resolve())
    local = pretrained_dir / path.name
    return str(local) if local.is_file() else name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=HERE / "train.yaml", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--name")
    parser.add_argument("--promote", action="store_true",
                        help="copy the run's best.pt to models/best.pt for detection + pose")
    args = parser.parse_args()

    project = load_project()
    params = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    for key in ("model", "epochs", "imgsz", "batch", "device", "name"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)

    data_yaml = project.dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        sys.exit(f"No dataset at {data_yaml}. Run 01_labelling/build_dataset.py first.")

    if str(params.get("device", "")).lower() != "cpu" and not torch.cuda.is_available():
        sys.exit(
            f"CUDA is not available (torch {torch.__version__}). Install a CUDA build of torch, "
            "or pass --device cpu to train on the CPU (slow)."
        )

    model = YOLO(resolve_model(str(params.pop("model")), project.pretrained_dir))
    model.train(data=str(data_yaml), project=str(project.runs_dir), **params)

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}")
    if args.promote:
        project.model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, project.model)
        print(f"Promoted to {project.model} (used by 03_inference)")
    else:
        print("Run again with --promote, or copy it to models/best.pt, to use it for inference.")


if __name__ == "__main__":
    main()
