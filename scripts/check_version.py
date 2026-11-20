"""Reruns a saved two-location run with the current code, for the version check in the full report.

Source, match line, and capture rate come from the saved run's summary, so the only differences
are the ones the new version made. Uses its own gallery file.

Example: python -m scripts.check_version
"""

import subprocess
import sys

from pipeline.config import load_config, resolve_path
from reporting.data import load_json


def main():
    check = load_config("report")["check"]
    for i, (before, after) in enumerate(zip(check["before"], check["after"])):
        saved = load_json(resolve_path("outputs/runs") / before / "summary.json")
        if saved is None:
            raise SystemExit(f"No saved run at outputs/runs/{before}")
        cmd = [sys.executable, "-m", "scripts.run_argus", "--sequence", saved["source"], "--location", after,
               "--gallery", check["gallery"], "--match-line", str(saved["match_line"])]
        if saved.get("capture_fps"):
            cmd += ["--capture-fps", str(saved["capture_fps"])]
        if i == 0:
            cmd.append("--reset")
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()