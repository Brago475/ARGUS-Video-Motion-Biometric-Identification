"""Builds the step-by-step demo as a saved Colab report, using the same steps as the live Colab.

Example: python -m scripts.make_demo
"""

import argparse
from datetime import date
from pathlib import Path

from pipeline.config import resolve_path
from reporting.demo_steps import header, run_and_show
from reporting.notebook import ReportNotebook

VIDEOS = Path("~/argus-work/test_videos").expanduser()
ENROLL = {"Actor 09": VIDEOS / "02-01-01-01-01-01-09.mp4", "Actor 15": VIDEOS / "02-01-03-01-01-01-15.mp4",
          "Actor 16": VIDEOS / "02-01-01-01-01-01-16.mp4", "Actor 24": VIDEOS / "02-01-01-01-01-01-24.mp4"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", default="outputs/demo/ravdess_ravdess_09/probe.mp4")
    parser.add_argument("--probe-name", default="Actor 09")
    parser.add_argument("--profile", default="outputs/profiles/ravdess.yaml")
    args = parser.parse_args()

    nb = ReportNotebook("ARGUS-Video step by step")
    header(nb, "The person was **never seen in training**. Four test people are enrolled, each from a "
               "**different** video; this video is the one to identify.")
    person = run_and_show(nb, resolve_path(args.probe), ENROLL, args.probe_name, args.profile)
    if person is not None:
        print(f"Probe: {person.status} {person.subject}, score {person.score}")
    out = resolve_path("outputs/reports") / f"ARGUS_Video_Demo_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()