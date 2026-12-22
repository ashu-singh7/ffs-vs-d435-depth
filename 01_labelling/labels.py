"""Reading the two label sources and writing YOLO segmentation label lines.

Sources, both keyed by image file stem:
    data/visiofirm/  images/ + labels/   YOLO-seg .txt, imported from VisioFirm exports
    data/labelme/    image + .json       earlier labelme labels

A stem present in both uses the VisioFirm labels (they are the newer edits).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from project import canonical_label

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class LabelledImage:
    stem: str
    image: Path
    polygons: list      # [(class_name, [x1, y1, x2, y2, ...] normalised 0..1)]
    source: str


def find_image(folder: Path, stem: str):
    for ext in IMAGE_EXTENSIONS:
        path = folder / f"{stem}{ext}"
        if path.is_file():
            return path
    return None


def read_labelme(project, errors):
    items = {}
    for json_path in sorted(project.labelme_dir.glob("*.json")):
        record = json.loads(json_path.read_text(encoding="utf-8"))
        image = json_path.parent / Path(record.get("imagePath") or "").name
        if not image.is_file():
            errors.append(f"{json_path.name}: image '{record.get('imagePath')}' not found")
            continue
        width, height = record["imageWidth"], record["imageHeight"]
        polygons = []
        for shape in record.get("shapes", []):
            label = canonical_label(project, shape["label"])
            points = shape.get("points") or []
            if shape.get("shape_type") == "rectangle" and len(points) == 2:
                (x1, y1), (x2, y2) = points
                points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            elif shape.get("shape_type", "polygon") != "polygon" or len(points) < 3:
                print(f"  skip {json_path.name}: unsupported {shape.get('shape_type')} '{label}'")
                continue
            coords = [c for x, y in points for c in (x / width, y / height)]
            polygons.append((label, coords))
        items[json_path.stem] = LabelledImage(json_path.stem, image, polygons, "labelme")
    return items


def read_visiofirm(project, errors):
    items = {}
    label_dir = project.visiofirm_dir / "labels"
    names = json.loads((project.visiofirm_dir / "classes.json").read_text(encoding="utf-8")) \
        if (project.visiofirm_dir / "classes.json").is_file() else project.classes
    for txt in sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []:
        image = find_image(project.visiofirm_dir / "images", txt.stem)
        if image is None:
            errors.append(f"visiofirm/labels/{txt.name}: no matching image")
            continue
        polygons = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            class_id = int(parts[0])
            if not 0 <= class_id < len(names):
                errors.append(f"visiofirm/labels/{txt.name}: class id {class_id} not in {names}")
                continue
            polygons.append((canonical_label(project, names[class_id]), [float(v) for v in parts[1:]]))
        items[txt.stem] = LabelledImage(txt.stem, image, polygons, "visiofirm")
    return items


def read_all(project):
    """Return ({stem: LabelledImage}, [error messages]) merged from both sources."""
    errors = []
    items = read_labelme(project, errors)
    for stem, item in read_visiofirm(project, errors).items():
        if stem in items:
            print(f"  {stem}: using VisioFirm labels (also in labelme)")
        items[stem] = item
    for item in items.values():
        for label, _ in item.polygons:
            if label not in project.classes:
                errors.append(f"{item.stem} ({item.source}): unknown label '{label}'")
    return items, errors


def yolo_lines(item: LabelledImage, class_ids):
    lines = []
    for label, coords in item.polygons:
        clipped = [min(max(c, 0.0), 1.0) for c in coords]
        lines.append(f"{class_ids[label]} " + " ".join(f"{c:.6f}" for c in clipped))
    return lines
