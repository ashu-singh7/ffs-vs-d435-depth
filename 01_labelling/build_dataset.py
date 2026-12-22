"""Stage 1d - build the YOLO segmentation training dataset from all labels.

    python build_dataset.py

Reads   data/visiofirm/ (VisioFirm exports) and data/labelme/ (earlier labels)
Writes  dataset/images/{train,val}, dataset/labels/{train,val}, dataset/data.yaml

dataset/ is regenerated from scratch every run, so never edit it by hand. The
train/val assignment is kept stable in data/split.yaml; new images are assigned
by a hash of their name.
"""

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import load_project  # noqa: E402
from labels import read_all, yolo_lines  # noqa: E402


def load_split(path: Path) -> dict:
    if not path.exists():
        return {"train": [], "val": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"train": list(data.get("train") or []), "val": list(data.get("val") or [])}


def assign_split(stem: str, split: dict, val_fraction: float) -> str:
    for name in ("train", "val"):
        if stem in split[name]:
            return name
    # Stable across runs and machines, unlike random.random().
    bucket = int(hashlib.md5(stem.encode()).hexdigest(), 16) % 1000
    return "val" if bucket < val_fraction * 1000 else "train"


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    project = load_project()
    class_ids = {name: i for i, name in enumerate(project.classes)}

    items, errors = read_all(project)
    if errors:
        print("Problems (fix the labels, or add an alias in project.yaml):")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    if not items:
        sys.exit("No labelled images found. Import a VisioFirm export first (import_export.py).")

    out = project.dataset_dir
    if out.exists():
        shutil.rmtree(out)
    for split_name in ("train", "val"):
        (out / "images" / split_name).mkdir(parents=True)
        (out / "labels" / split_name).mkdir(parents=True)

    split = load_split(project.split_file)
    new_split = {"train": [], "val": []}
    instances = {"train": Counter(), "val": Counter()}
    sources = Counter()

    for stem, item in sorted(items.items()):
        split_name = assign_split(stem, split, project.val_fraction)
        shutil.copy2(item.image, out / "images" / split_name / f"{stem}{item.image.suffix}")
        lines = yolo_lines(item, class_ids)
        # An empty label file is valid: the image is used as a background example.
        (out / "labels" / split_name / f"{stem}.txt").write_text("\n".join(lines) + "\n" if lines else "")
        new_split[split_name].append(stem)
        instances[split_name].update(label for label, _ in item.polygons)
        sources[item.source] += 1

    data_yaml = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(project.classes)),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    project.split_file.write_text(
        "# Which labelled image (by file stem) goes to which split.\n"
        "# build_dataset.py adds new images here automatically; edit by hand to move one.\n"
        + yaml.safe_dump({k: sorted(v) for k, v in new_split.items()}, sort_keys=False),
        encoding="utf-8",
    )

    print(f"Dataset written to {out}   ({', '.join(f'{n} from {s}' for s, n in sources.items())})")
    for split_name in ("train", "val"):
        counts = ", ".join(f"{c}={instances[split_name][c]}" for c in project.classes)
        print(f"  {split_name:5s}: {len(new_split[split_name]):3d} images   {counts}")


if __name__ == "__main__":
    main()
