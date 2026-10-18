"""Loads project settings from configs/datasets.yaml."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_path(value: str) -> Path:
    """Expand ~ and treat relative paths as relative to the project root."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def drive_root(cfg: dict) -> Path:
    """Return the mounted Drive folder, or stop with a clear message if it is not mounted."""
    root = resolve_path(cfg["paths"]["drive_mount"])
    if not os.path.ismount(root):
        raise RuntimeError(f"Drive is not mounted at {root}. Run: bash scripts/drive.sh mount")
    return root