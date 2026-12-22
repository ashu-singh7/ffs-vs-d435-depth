"""Stage 3a - 2D detection + instance segmentation with the trained model (no depth).

    python detect.py ../01_labelling/dataset/images/val     # folder
    python detect.py photo.png --show                       # single image
    python detect.py video.mp4                              # video
    python detect.py 0 --show                               # webcam 0

Annotated results are saved to outputs/detect/.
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
    parser.add_argument("source", help="image, folder, video, glob, or webcam index")
    parser.add_argument("--model", default=project.model, type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    parser.add_argument("--device", default=None, help="GPU index or 'cpu' (default: auto)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(str(args.model))
    kwargs = {"imgsz": args.imgsz} if args.imgsz else {}
    results = model.predict(
        source, conf=args.conf, device=args.device, show=args.show, stream=True, save=True,
        project=str(project.outputs_dir), name="detect", exist_ok=True, verbose=False, **kwargs,
    )

    save_dir = None
    for r in results:
        save_dir = r.save_dir
        found = [f"{r.names[int(c)]} {float(p):.2f}" for c, p in zip(r.boxes.cls, r.boxes.conf)]
        print(f"{Path(r.path).name}: {', '.join(found) if found else 'nothing detected'}")
    print(f"\nSaved to {save_dir}")


if __name__ == "__main__":
    main()
