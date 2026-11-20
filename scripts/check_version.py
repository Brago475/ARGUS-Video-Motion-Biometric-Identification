"""Reruns a saved set of runs with the current code: same videos, same match line, its own gallery.

Sets are in configs/report.yaml: check (ChokePoint, two entrances) and example (RAVDESS videos).

Examples:
  python -m scripts.check_version
  python -m scripts.check_version --set example
"""

import argparse
import subprocess
import sys
from pathlib import Path

from pipeline.config import load_config, resolve_path
from reporting.data import load_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="check", choices=["check", "example"])
    args = parser.parse_args()

    cfg = load_config("report")[args.set]
    profile = resolve_path(cfg["profile"]) if cfg.get("profile") else None
    for i, (before, after) in enumerate(zip(cfg["before"], cfg["after"])):
        saved = load_json(resolve_path("outputs/runs") / before / "summary.json")
        if saved is None:
            raise SystemExit(f"No saved run at outputs/runs/{before}")
        source = saved["source"]
        kind = "--video" if Path(source).expanduser().is_file() else "--sequence"
        cmd = [sys.executable, "-m", "scripts.run_argus", kind, source, "--location", after,
               "--gallery", cfg["gallery"], "--match-line", str(saved["match_line"])]
        if saved.get("capture_fps"):
            cmd += ["--capture-fps", str(saved["capture_fps"])]
        if profile and profile.exists():
            cmd += ["--profile", str(profile)]
        if i == 0:
            cmd.append("--reset")
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()