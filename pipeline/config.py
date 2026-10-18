"""Loads project settings from the configs folder."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name: str = "datasets") -> dict:
    """Load configs/<name>.yaml."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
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