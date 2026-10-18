"""Packs the capture dataset and uploads it to Kaggle as a private dataset.

First upload:  python -m scripts.kaggle_upload --new
Later updates: python -m scripts.kaggle_upload -m "Add MEAD"
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from pipeline.config import captures_dir, load_config, resolve_path


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    with open(Path("~/.kaggle/kaggle.json").expanduser()) as f:
        return json.load(f)["username"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", action="store_true", help="create the dataset instead of adding a version")
    parser.add_argument("-m", "--message", default="Update captures")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    kaggle_cfg = load_config("kaggle")
    source = captures_dir(data_cfg)
    if not (source / "splits.json").exists():
        raise SystemExit(f"No capture dataset at {source}")

    staging = resolve_path(data_cfg["paths"]["work_dir"]) / "kaggle_upload"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        print(f"Packing {source}")
        shutil.make_archive(str(staging / "captures"), "zip", root_dir=source)
        meta = {
            "title": kaggle_cfg["dataset_title"],
            "id": f"{kaggle_username()}/{kaggle_cfg['dataset_slug']}",
            "licenses": [{"name": "other"}],
        }
        with open(staging / "dataset-metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        if args.new:
            cmd = ["kaggle", "datasets", "create", "-p", str(staging)]
        else:
            cmd = ["kaggle", "datasets", "version", "-p", str(staging), "-m", args.message]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()