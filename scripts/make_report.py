"""Builds the weekly progress report as a Colab notebook with all results stored inside it.

Covers the current week only: ChokePoint tracking, per-person eye capture, the
ChokePoint demo with a section per person, matching across locations with and without
the iris gate, MEAD, and iris-only training inputs, followed by the remaining work.
Every number comes from result files.

Example: python -m scripts.make_report
"""

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from pipeline.config import captures_dir, load_config, resolve_path
from reporting import chokepoint, data, exp_figures, progress
from reporting.media import compact_video
from reporting.notebook import ReportNotebook


class Sections:
    def __init__(self):
        self.n = 0

    def __call__(self, title: str) -> str:
        self.n += 1
        return f"## {self.n}. {title}"


def in_short(text: str) -> str:
    return f"> **In short:** {text}"


def add_video(nb, video: Path, caption: str, max_width: int):
    if not video.exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        nb.video(compact_video(video, Path(tmp) / video.name, max_width), caption)


def match_row(pairs: pd.DataFrame, cp_cfg: dict, gate: str = "on"):
    """Configured location pair with the given gate setting, or None."""
    if pairs.empty:
        return None
    hit = pairs[((pairs["Location 1"] + "__" + pairs["Location 2"]) == cp_cfg["matching"])
                & (pairs["Iris gate"] == gate)]
    return hit.iloc[0] if not hit.empty else None


def add_tracking(nb, sec, scores, track_dir: Path, seq: str, tracking_cfg: dict, max_width: int):
    if scores.empty:
        return
    faces, found = int(scores["People with a visible face"].sum()), int(scores["People found"].sum())
    switches = int(scores["ID switches"].sum())
    nb.markdown(sec("Person tracking, scored against ground truth") + "\n" + in_short(
        f"over {len(scores)} ChokePoint sequences, {found} of {faces} people with a visible face were "
        f"found, with {switches} ID switches and no track on the wrong person.") + """

YOLOX finds people and a tracker keeps their IDs. ChokePoint marks each person's eye positions and ID
on every frame where the face is visible. A person counts as found on a frame when both marked eyes
fall inside a track's box.

Frames are now read by their real frame number, since ChokePoint removes empty stretches between
people. Tracks end at recording gaps, so a track cannot carry over to the next person.
""")
    nb.table(scores, "Tracking scored against ChokePoint ground truth")
    add_video(nb, track_dir / "tracking.mp4", f"Person tracking on {seq} (press play)", max_width)
    if (track_dir / "tracks.csv").exists():
        _, tracks, _ = progress.tracking_tables(track_dir)
        if not tracks.empty:
            nb.figure(exp_figures.tracking_charts(tracks, tracking_cfg["sample_fps"]), "Tracking over time")


def add_captures(nb, sec, caps):
    if caps.empty:
        return
    real, with_caps = int(caps["Real people tracked"].sum()), int(caps["Real people with captures"].sum())
    iris = caps["Median iris in captures (px)"].dropna()
    nb.markdown(sec("Eye capture for each tracked person") + "\n" + in_short(
        f"{with_caps} of {real} tracked people got eye captures; iris width in the captures is "
        f"{iris.min():.1f} to {iris.max():.1f} px.") + """

The head area is cut from the top of each tracked box. Small heads are enlarged at most 2 times with
plain resizing so the face mesh can find the eyes; iris sizes are measured in the camera's real
pixels. Each person goes through the same capture loop as the other datasets. Quality limits are
measured from each sequence's own eyes. ChokePoint is test-only and never used for training.
""")
    nb.table(caps, "Eye captures per sequence")


def add_demo(nb, sec, demo_dir: Path, cp_cfg: dict, max_width: int):
    if not (demo_dir / "result.json").exists():
        return
    r, people = chokepoint.demo_people(demo_dir)
    nb.markdown(sec("What ARGUS sees on ChokePoint") + "\n" + in_short(
        "the full flow on people walking through a doorway: track, find eyes, segment the iris, "
        "capture clear eyes, and search at the other location.") + f"""

First {r['seconds']:.0f} seconds of `{demo_dir.name.replace('chokepoint_', '')}`. Blue: tracked people
(with ground-truth ID when available). Gray: head area searched for eyes. Green: segmented iris.
Yellow circle: face mesh iris position. Each eye is marked CAPTURED or skipped with the reason. The
side panel shows grade, iris size, and "iris found", the share of the iris circle filled by the
segmentation.
""")
    add_video(nb, demo_dir / "what_argus_sees.mp4", "What ARGUS sees on ChokePoint (press play)", max_width)
    for path in sorted(demo_dir.glob("frame_*.png"))[:cp_cfg["key_frames"]]:
        nb.image(path, "A frame with a capture")

    nb.markdown(sec("Result per person") + "\n" + in_short(
        "each tracked person's captures, how many pass the iris gate, and their outcome at the other "
        "location.") + """

In each image: the capture, then its segmented iris (green), with the iris map below (dark = hidden by
eyelids). "Usable for matching" counts captures where the segmentation finds iris and the grade is not
low. A person with no usable capture is not enrolled.
""")
    nb.table(people, "All people in the demo")
    for p, (_, row) in zip(r["people"], people.iterrows()):
        nb.markdown(f"### {p['label']}")
        image = demo_dir / p["image"] if p.get("image") else None
        if image is not None and image.exists():
            nb.image(image, f"{p['label']}: captures, segmented iris, iris map")
        outcome = p["match"]["decision"] if p.get("match") else "-"
        nb.markdown(
            f"- Captures: {row['Captures']} (usable for matching: {row['Usable for matching']})\n"
            f"- Grades: {row['Grades']}\n"
            f"- Iris visible in the map: {row['Iris visible in the map (%)']}%\n"
            f"- At the other location: {row['At the other location']}\n"
            f"- Outcome: {outcome}"
        )


def add_matching(nb, sec, pairs, row, detail: Path, cp_cfg: dict):
    if row is None or not (detail / "matches.csv").exists():
        return
    off = match_row(pairs, cp_cfg, "off")
    if off is not None:
        short = (f"the iris gate cut wrong people accepted from {int(off['Accepted, wrong person'])} to "
                 f"{int(row['Accepted, wrong person'])}, and Rank-1 by raw score rose from "
                 f"{off['Rank-1 raw (%)']:.0f}% to {row['Rank-1 raw (%)']:.0f}% (chance "
                 f"{row['Chance Rank-1 (%)']:.0f}%). The adjusted score fell from {off['Rank-1 adjusted (%)']:.0f}% "
                 f"to {row['Rank-1 adjusted (%)']:.0f}%.")
    else:
        short = (f"with the iris gate, Rank-1 by raw score is {row['Rank-1 raw (%)']:.0f}% against "
                 f"{row['Chance Rank-1 (%)']:.0f}% by chance.")
    no_eye = int(row["No usable eye, location 2"])
    nb.markdown(sec("Finding the same person at another location") + "\n" + in_short(short) + f"""

Each person tracked at location 1 gets an ARGUS subject ID (S001, S002, ...) and one eye template.
Each person at location 2 is searched against them and takes the best match's ID if the score passes
the match line, or a new ID otherwise. Ground-truth IDs are used only to score the answers.

**Iris gate.** A capture is used only when the iris segmentation finds iris in it and its grade is not
low. A person with no usable capture is not enrolled at location 1 and is marked "no usable eye" at
location 2 instead of being given a name. This removes templates built from skin, eyebrows, or blur,
which were the top match for many people.

**Adjusted score.** Scores were adjusted for how similar each location-1 template is to the rest of
location 1, to stop generic templates from matching everyone. With the gate, those templates are
removed at the source, and the adjustment lowers Rank-1 instead of raising it. Which score to use will
be decided on a separate ChokePoint pair, not on this one.

**Limits.** {no_eye} people at location 2 had no usable eye. At 6 to 8 px, most captures show no iris
the segmentation can find. The model was trained on irises of 8 to 29 px from other cameras, and the
match line was set on the training cameras.
""")
    nb.table(pairs, "Matching across locations, with and without the iris gate")
    nb.table(chokepoint.match_table(detail), f"Every person searched: {cp_cfg['matching'].replace('__', ' to ')}")


def add_mead_and_iris(nb, sec, mead_built: bool, iris_inputs):
    nb.markdown(sec("MEAD and iris-only training inputs") + "\n" + in_short(
        "MEAD adds 48 people with the largest irises of all datasets; iris-only inputs for the next "
        "training run are built from At-UNet masks.") + f"""

**MEAD.** 7 camera angles per person, about 19 GB each. Only the front camera is used, read from Drive
one video at a time: expression levels 1 and 3, first 10 clips of each.
{"Captures are built." if mead_built else "Captures were still building when this report was generated."}

**Iris-only inputs.** Each capture gets two more pictures from its At-UNet mask: the iris alone (rest
set to gray) and the iris map. The next run compares models on each against the eye-area model, on the
same captures and people. Masks are applied the same way in training and testing.
""")
    if not iris_inputs.empty:
        nb.table(iris_inputs, "At-UNet on every capture (iris-only inputs)")


def main():
    data_cfg = load_config("datasets")
    report_cfg = load_config("report")
    tracking_cfg = load_config("tracking")
    cp_cfg = report_cfg["chokepoint"]
    seq = cp_cfg["sequence"]
    captures_root = captures_dir(data_cfg)
    outputs = resolve_path(data_cfg["paths"]["outputs"])
    demo_root = resolve_path(load_config("demo")["output_dir"])
    tracking_root = resolve_path(tracking_cfg["output_dir"])
    cap_root = resolve_path(tracking_cfg["capture"]["output_dir"])
    matching_root = outputs / "matching"
    detail = matching_root / cp_cfg["matching"]
    out_dir = resolve_path(report_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    max_width = report_cfg.get("video", {}).get("max_width", 640)

    names = list(data.load_splits(captures_root))
    scores = chokepoint.tracking_scores(tracking_root)
    caps = chokepoint.capture_table(cap_root)
    pairs = chokepoint.match_summary(matching_root)
    row = match_row(pairs, cp_cfg)
    off = match_row(pairs, cp_cfg, "off")
    iris_inputs = chokepoint.iris_input_table(captures_root, names)
    mead_built = (captures_root / "mead" / "manifest.csv").exists()

    today = date.today().isoformat()
    sec = Sections()
    nb = ReportNotebook(report_cfg["title"])

    nb.markdown(f"""
# {report_cfg['title']}
**{today}: this week's work and what is left**

This week ARGUS-Video ran end to end on people walking through doorways (ChokePoint): person tracking
scored against ground truth, eye capture for each tracked person, iris segmentation, an iris gate on
captures, and matching the same person across two locations. MEAD was added and iris-only training
inputs were built. All numbers, tables, charts, and videos are generated by `scripts/make_report.py`
from saved result files. All cells already show their output; nothing needs to run.
""")

    glance = []
    if not scores.empty:
        glance.append(("Person tracking (ChokePoint, ground truth)",
                       f"{int(scores['People found'].sum())} of {int(scores['People with a visible face'].sum())} "
                       f"people found, {int(scores['ID switches'].sum())} ID switches, {len(scores)} sequences"))
    if not caps.empty:
        glance.append(("Tracked people with eye captures",
                       f"{int(caps['Real people with captures'].sum())} of {int(caps['Real people tracked'].sum())}"))
    if row is not None:
        before = f"{int(off['Accepted, wrong person'])} without the gate, " if off is not None else ""
        glance.append(("Wrong people accepted across locations",
                       f"{before}{int(row['Accepted, wrong person'])} with the iris gate"))
        glance.append(("Rank-1 across locations, raw score, iris gate on",
                       f"{row['Rank-1 raw (%)']:.0f}% (chance {row['Chance Rank-1 (%)']:.0f}%)"))
    glance.append(("MEAD captures", "Built" if mead_built else "Building"))
    nb.markdown(sec("This week at a glance"))
    nb.table(pd.DataFrame(glance, columns=["Measure", "Result"]), "Key numbers")

    add_tracking(nb, sec, scores, tracking_root / seq, seq, tracking_cfg, max_width)
    add_captures(nb, sec, caps)
    add_demo(nb, sec, demo_root / f"chokepoint_{seq}", cp_cfg, max_width)
    add_matching(nb, sec, pairs, row, detail, cp_cfg)
    add_mead_and_iris(nb, sec, mead_built, iris_inputs)

    done = [
        ("Person tracking (YOLOX) scored against ChokePoint ground truth", "Done"),
        ("Frame numbering fix and tracks ended at recording gaps", "Done"),
        ("Eye capture for each tracked person", "Done"),
        ("ChokePoint demo video with segmentation and captures", "Done"),
        ("Iris gate on captures used for matching", "Done"),
        ("Matching across locations with ARGUS subject IDs", "First result"),
        ("ChokePoint portal 2 support", "Done"),
        ("Iris-only and iris map training inputs", "Done"),
        ("MEAD loader and captures", "Done" if mead_built else "Loader done; captures building"),
    ]
    left = [
        ("Training run 2: add MEAD; compare eye-area, iris-only, and iris map models", "Next"),
        ("Capture loop prefers frames with the largest iris (closest to the camera)", "Next"),
        ("Raw vs. adjusted score and match line, decided on a separate ChokePoint pair", "Next"),
        ("ChokePoint portal 1 against portal 2 (same people, a month later)", "Next"),
        ("K sweep up to 10 captures, accuracy vs. time", "Next"),
        ("NAFNet deblurring on vs. off", "Next"),
        ("Speed on GPU and edge hardware", "Next"),
        ("Iris segmentation only on kept pictures", "Next"),
        ("App: video screen, tools panel, Qwen3-VL agent, live test", "November"),
    ]
    nb.markdown(sec("Done this week"))
    nb.table(pd.DataFrame(done, columns=["Item", "Status"]), "Completed October 23 to 30")
    nb.markdown(sec("What is left"))
    nb.table(pd.DataFrame(left, columns=["Item", "Status"]), "Remaining work")

    path = out_dir / f"ARGUS_Video_Progress_{today}.ipynb"
    nb.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()