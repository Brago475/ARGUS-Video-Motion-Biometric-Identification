"""Loads project settings from the configs folder."""

import copy
import json
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name: str = "datasets") -> dict:
    """Load configs/<name>.yaml."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def resolve_path(value) -> Path:
    """Expand ~ and treat relative paths as relative to the project root."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def drive_root(cfg: dict) -> Path:
    """Return the mounted Drive folder, or stop with a clear message if it is not mounted."""
    root = resolve_path(cfg["paths"]["drive_mount"])
    if not os.path.ismount(root):
        raise RuntimeError(f"Drive is not mounted at {root}. Run: bash scripts/drive.sh mount")
    return root


def deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of base with override applied, merging nested dicts."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def pipeline_config(profile: Path | None = None) -> dict:
    """Pipeline settings, with a dataset quality profile applied when given."""
    cfg = load_config("pipeline")
    if profile is not None:
        with open(profile) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f))
    return cfg


def captures_dir(data_cfg: dict) -> Path:
    return resolve_path(data_cfg["paths"]["captures"])


def profile_path(data_cfg: dict, dataset: str) -> Path:
    return resolve_path(data_cfg["paths"]["profiles"]) / f"{dataset}.yaml"


def splits_path(data_cfg: dict) -> Path:
    return captures_dir(data_cfg) / "splits.json"


def load_splits(data_cfg: dict) -> dict:
    path = splits_path(data_cfg)
    if not path.exists():
        raise RuntimeError(f"No splits file at {path}. Run: python -m scripts.make_splits")
    with open(path) as f:
        return json.load(f)