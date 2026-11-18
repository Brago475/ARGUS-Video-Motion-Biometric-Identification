"""Uploads the restorer's starting weights and the current ARGUS embedder to Kaggle as a
private dataset, so restoration training on Kaggle uses the same files as the server.

First upload:  python -m scripts.kaggle_upload_models --new
Later updates: python -m scripts.kaggle_upload_models -m "New embedder"
"""

import argparse
import json
import shutil
import subprocess

from pipeline.config import load_config, resolve_path
from scripts.kaggle_upload import kaggle_username


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", action="store_true", help="create the dataset instead of adding a version")
    parser.add_argument("-m", "--message", default="Update models")
    args = parser.parse_args()

    kaggle_cfg = load_config("kaggle")
    model_dir = resolve_path(load_config("live")["model_dir"]).resolve()
    files = [resolve_path(load_config("restore")["model"]["init"]), model_dir / "embedder.pt"]
    for f in files:
        if not f.exists():
            raise SystemExit(f"Missing {f}")

    staging = resolve_path(load_config("datasets")["paths"]["work_dir"]) / "kaggle_models"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, staging / f.name)
    (staging / "models.json").write_text(json.dumps({f.name: str(f) for f in files}, indent=2))
    (staging / "dataset-metadata.json").write_text(json.dumps({
        "title": kaggle_cfg["models_dataset_title"],
        "id": f"{kaggle_username()}/{kaggle_cfg['models_dataset_slug']}",
        "licenses": [{"name": "other"}],
    }, indent=2))

    if args.new:
        cmd = ["kaggle", "datasets", "create", "-p", str(staging)]
    else:
        cmd = ["kaggle", "datasets", "version", "-p", str(staging), "-m", args.message]
    subprocess.run(cmd, check=True)
    print(f"Uploaded {', '.join(f.name for f in files)} (embedder from {model_dir.name})")


if __name__ == "__main__":
    main()