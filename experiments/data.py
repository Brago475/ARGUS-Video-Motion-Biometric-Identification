"""Test captures, the trained encoder, cached embeddings, and result files shared by the experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.encoder import Encoder
from pipeline.config import load_config, pipeline_config, profile_path, resolve_path
from training.data import load_captures
from training.evaluate import VIDEO_KEY, embed_captures

RANK_PATTERN = r"_(\d+)\.png$"


def experiments_config() -> dict:
    return load_config("experiments")


def output_dir(name: str) -> Path:
    path = resolve_path(experiments_config()["output_dir"]) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_dir() -> Path:
    return resolve_path(load_config("live")["model_dir"])


def load_encoder(device: str | None = None) -> Encoder:
    return Encoder.from_checkpoint(model_dir() / "embedder.pt", device)


def dataset_pipeline_cfg(name: str) -> dict:
    profile = profile_path(load_config("datasets"), name)
    return pipeline_config(profile if profile.exists() else None)


def trained_datasets() -> list[str]:
    """Dataset list from configs/train.yaml, at the top level or inside one section."""
    cfg = load_config("train")
    if "datasets" in cfg:
        return cfg["datasets"]
    for section in cfg.values():
        if isinstance(section, dict) and "datasets" in section:
            return section["datasets"]
    raise KeyError("configs/train.yaml has no datasets list")


def load_split(split: str = "test") -> pd.DataFrame:
    """Captures of one split, with "order" = 1 for the best capture of each eye in each video."""
    data_cfg = load_config("datasets")
    df = load_captures(resolve_path(data_cfg["paths"]["captures"]), trained_datasets())
    df = df[df["split"] == split].reset_index(drop=True)
    rank = df["path"].str.extract(RANK_PATTERN, expand=False)
    if rank.isna().any():
        raise ValueError("Capture file names must end in _<rank>.png")
    df["capture_rank"] = rank.astype(int)
    df["order"] = df.groupby(VIDEO_KEY + ["side"])["capture_rank"].rank(method="first").astype(int)
    return df


def embeddings(encoder: Encoder, df: pd.DataFrame, name: str) -> np.ndarray:
    """Embeddings of every capture in df, cached until the model or the capture list changes."""
    cache = output_dir("cache") / f"{name}_embeddings.npz"
    weights = (model_dir() / "embedder.pt").resolve()
    key = f"{weights}:{weights.stat().st_mtime_ns}"
    paths = df["image_path"].tolist()
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if str(data["key"]) == key and data["paths"].tolist() == paths:
            return data["emb"]
    emb = embed_captures(encoder, paths)
    np.savez(cache, emb=emb, paths=np.array(paths), key=np.array(key))
    return emb


def _plain(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def save_results(name: str, results: dict, tables: dict[str, pd.DataFrame] | None = None) -> Path:
    out = output_dir(name)
    payload = {"model": str(model_dir().resolve()), **results}
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=_plain))
    for table_name, table in (tables or {}).items():
        table.to_csv(out / f"{table_name}.csv", index=False)
    return out


def print_table(df: pd.DataFrame):
    with pd.option_context("display.width", 220, "display.max_columns", 60):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))