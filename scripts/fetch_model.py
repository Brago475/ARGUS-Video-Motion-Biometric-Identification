"""Downloads a trained model from the latest saved version of the Kaggle notebook.

Example: python -m scripts.fetch_model --run run_none --name 2026-10-18-none
The model goes to <models>/<name>/, and <models>/current points to it unless --no-current.
"""

import argparse
import json
import shutil
import subprocess

from pipeline.config import load_config, resolve_path
from scripts.kaggle_upload import kaggle_username

FILES = ("embedder.pt", "metrics.json", "history.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="output folder in the notebook, e.g. run_none")
    parser.add_argument("--name", required=True, help="folder name for this model on the server")
    parser.add_argument("--no-current", action="store_true")
    args = parser.parse_args()

    kaggle_cfg = load_config("kaggle")
    data_cfg = load_config("datasets")
    models_root = resolve_path(load_config("live")["model_dir"]).parent
    staging = resolve_path(data_cfg["paths"]["work_dir"]) / "kaggle_output"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    try:
        kernel = f"{kaggle_username()}/{kaggle_cfg['kernel_slug']}"
        subprocess.run(["kaggle", "kernels", "output", kernel, "-p", str(staging)], check=True)
        source = staging / args.run
        if not (source / "embedder.pt").exists():
            found = sorted(p.parent.name for p in staging.rglob("embedder.pt"))
            raise SystemExit(f"No embedder.pt in {args.run}. Runs found: {found}")

        target = models_root / args.name
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            if (source / name).exists():
                shutil.copy2(source / name, target / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if not args.no_current:
        current = models_root / "current"
        if current.is_symlink() or current.exists():
            current.unlink()
        current.symlink_to(args.name)

    with open(target / "metrics.json") as f:
        test = json.load(f)["test"]["all"]
    print(f"Saved {target}{'' if args.no_current else ' (now current)'}")
    print(f"  test rank1 {100 * test['rank1']:.2f}%  eer {100 * test['eer']:.2f}%")


if __name__ == "__main__":
    main()