"""Loads project.yaml, the settings shared by the labelling, training and inference stages.

Stage scripts live one folder down, so they add the project root to sys.path:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from project import load_project
"""

from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parent


def load_project() -> SimpleNamespace:
    """Return settings with every entry under `paths` resolved to an absolute Path."""
    data = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
    paths = {key: (ROOT / value).resolve() for key, value in data["paths"].items()}
    aliases = {k.lower(): v for k, v in (data.get("label_aliases") or {}).items()}
    return SimpleNamespace(
        root=ROOT,
        classes=list(data["classes"]),
        label_aliases=aliases,
        val_fraction=float(data.get("val_fraction", 0.2)),
        **paths,
    )


def canonical_label(project: SimpleNamespace, label: str) -> str:
    """Map a raw label-file spelling onto the canonical class name."""
    label = label.strip()
    return project.label_aliases.get(label.lower(), label)
