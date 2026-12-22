"""Stage 1b - build a zip to upload into a VisioFirm project.

    python make_upload.py              # new captures from data/images (not yet labelled)
    python make_upload.py --labelled   # every labelled image WITH its labels, to review/edit

The zip is flat: images, one YOLO .txt per labelled image, and a data.yaml with
the project classes, which is the layout VisioFirm's importer reads. Written to
data/upload/<name>.zip.

Note: VisioFirm reads a 4-point polygon as an oriented box, so in a
Segmentation project such a label is dropped on import (rare for real outlines).
"""

import argparse
import sys
import time
import zipfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import load_project  # noqa: E402
from labels import IMAGE_EXTENSIONS, read_all, yolo_lines  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labelled", action="store_true",
                        help="upload labelled images with their labels instead of new captures")
    args = parser.parse_args()

    project = load_project()
    items, errors = read_all(project)
    if errors and args.labelled:
        sys.exit("Fix these first:\n  " + "\n  ".join(errors))

    if args.labelled:
        class_ids = {name: i for i, name in enumerate(project.classes)}
        entries = [(item.image, yolo_lines(item, class_ids)) for _, item in sorted(items.items())]
        name = "labelled"
    else:
        captures = sorted(p for p in project.images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        entries = [(p, None) for p in captures if p.stem not in items]
        name = "new"
        if not entries:
            sys.exit(f"No unlabelled images in {project.images_dir}. Capture some with capture.py.")

    project.upload_dir.mkdir(parents=True, exist_ok=True)
    zip_path = project.upload_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for image, lines in entries:
            zf.write(image, image.name)
            if lines is not None:
                zf.writestr(f"{image.stem}.txt", "\n".join(lines) + "\n")
        zf.writestr("data.yaml", yaml.safe_dump({"names": project.classes, "nc": len(project.classes)}))

    print(f"{len(entries)} image(s) -> {zip_path}")
    print(f"In VisioFirm: Segmentation project, classes exactly: {', '.join(project.classes)}")


if __name__ == "__main__":
    main()
