"""Stage 1c - import a VisioFirm YOLO export into data/visiofirm/.

    python import_export.py path/to/<project>_yolo.zip

In VisioFirm export with format YOLO (any train/val/test split; the split is
ignored here, data/split.yaml decides it). Images and labels from every split
are merged into data/visiofirm/images and data/visiofirm/labels; an image
already there is replaced by the newer export.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import canonical_label, load_project  # noqa: E402
from labels import IMAGE_EXTENSIONS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_zip", type=Path)
    args = parser.parse_args()

    project = load_project()
    with zipfile.ZipFile(args.export_zip) as zf:
        if "data.yaml" not in zf.namelist():
            sys.exit(f"{args.export_zip} has no data.yaml - export from VisioFirm with format YOLO.")
        names = yaml.safe_load(zf.read("data.yaml")).get("names", [])
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        unknown = [n for n in names if canonical_label(project, n) not in project.classes]
        if unknown:
            sys.exit(f"Export has classes {unknown} that are not in project.yaml {project.classes}.")

        # Remap the export's class ids onto project.yaml's order.
        remap = {i: project.classes.index(canonical_label(project, n)) for i, n in enumerate(names)}
        images_out = project.visiofirm_dir / "images"
        labels_out = project.visiofirm_dir / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        n_images = n_labels = 0
        for member in zf.namelist():
            path = PurePosixPath(member)
            if len(path.parts) != 3:           # <split>/images|labels/<file>
                continue
            if path.parts[1] == "images" and path.suffix.lower() in IMAGE_EXTENSIONS:
                (images_out / path.name).write_bytes(zf.read(member))
                n_images += 1
            elif path.parts[1] == "labels" and path.suffix == ".txt":
                lines = []
                for line in zf.read(member).decode("utf-8").splitlines():
                    parts = line.split()
                    if parts:
                        lines.append(" ".join([str(remap[int(parts[0])])] + parts[1:]))
                (labels_out / path.name).write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
                n_labels += 1

    # Labels are stored in project.yaml order; record it so later class edits are detected.
    (project.visiofirm_dir / "classes.json").write_text(json.dumps(project.classes), encoding="utf-8")
    print(f"Imported {n_images} images, {n_labels} label files into {project.visiofirm_dir}")
    print("Next: python build_dataset.py")


if __name__ == "__main__":
    main()
