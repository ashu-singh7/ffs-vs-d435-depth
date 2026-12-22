"""Stage 1b - launch VisioFirm (the labelling tool) and print the steps.

    python label.py

Uses the VisioFirm checkout and venv set as `visiofirm_app` in project.yaml.
It opens in the browser; stop it with Ctrl+C.
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import load_project  # noqa: E402

STEPS = """\
VisioFirm steps
  1. New project -> type "Segmentation", classes exactly: {classes}
     Upload a zip from {upload_dir} (python make_upload.py builds it).
  2. Auto-label: AI pre-annotation -> "Ultralytics Model", model path:
       {model}
     (boxes come from your model, masks from SAM2). Review and fix every image.
  3. Export -> format YOLO -> then:
       python import_export.py <downloaded zip>
       python build_dataset.py
"""


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    project = load_project()
    app = project.visiofirm_app
    python = app / ".venv" / "Scripts" / "python.exe"
    if not (app / "run.py").is_file() or not python.is_file():
        sys.exit(f"VisioFirm not found at {app} (expected run.py and .venv). "
                 "Set paths.visiofirm_app in project.yaml.")
    check = subprocess.run([str(python), "-c", "import flask_login, waitress, ultralytics, groundingdino"],
                           cwd=app, capture_output=True, text=True)
    if check.returncode != 0:
        missing = check.stderr.strip().splitlines()[-1] if check.stderr.strip() else "unknown error"
        sys.exit(f"VisioFirm's environment is not installed ({missing}). Install it with:\n"
                 f'  cd "{app}"\n  .venv\\Scripts\\python.exe -m pip install -e .')

    print(STEPS.format(classes=", ".join(project.classes), upload_dir=project.upload_dir,
                       model=project.model))
    try:
        subprocess.run([str(python), "run.py"], cwd=app, check=False)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
