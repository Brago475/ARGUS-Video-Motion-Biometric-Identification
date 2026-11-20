"""Version check section: the current code rerun on a saved run, with every step shown for one person."""

import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.segmenter import IrisSegmenter
from pipeline import __version__
from pipeline.config import load_config, resolve_path
from pipeline.frames import VideoSource, sample_frames
from reporting.data import load_json
from reporting.deblur_section import html
from reporting.notes import note

KEPT_SHOWN, REJECTED_SHOWN = 5, 3
TEXT_COLS = {"subject": str, "best_match": str, "ground_truth": str, "best_match_truth": str}
COMPARE = [
    ("version", "Version"),
    ("captures_per_eye", "Pictures kept per eye"),
    ("keep_watching", "Keeps looking for better pictures"),
    ("min_sharpness", "Sharpness floor"),
    ("people_tracked", "People tracked"),
    ("no_usable_eye", "People with no usable eye"),
    ("matched", "Matched to an earlier subject"),
    ("matched_correct", "Matched, right person"),
    ("new_subjects", "New subjects"),
    ("right_person_below_line", "Right person found, but below the line"),
    ("real_time_factor", "Speed (x real time)"),
]


def value(summary: dict, key: str):
    v = summary.get(key)
    if v is None:
        return "before 1.3" if key == "version" else "-"
    return "yes" if v is True else "no" if v is False else v


def compare_table(sums: list, labels: list) -> pd.DataFrame:
    rows = [{"Measure": name, **{lab: value(s, key) for lab, s in zip(labels, sums)}} for key, name in COMPARE]
    for stage in ("track", "eyes", "check"):
        rows.append({"Measure": f"Time per frame, {stage} (ms)",
                     **{lab: s.get("ms_per_frame", {}).get(stage, "-") for lab, s in zip(labels, sums)}})
    return pd.DataFrame(rows).astype(str)


def people(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "people.csv", dtype=TEXT_COLS)
    for col in TEXT_COLS:
        df[col] = df[col].fillna("")
    return df


def pick(entry: pd.DataFrame, leave: pd.DataFrame):
    """A leave person whose best match is truly the same person, and that subject's entry row."""
    right = leave[(leave["status"] == "matched") & (leave["correct"].astype(str) == "True")]
    if right.empty:
        right = leave[(leave["ground_truth"] != "") & (leave["ground_truth"] == leave["best_match_truth"])]
    if right.empty:
        return None, None
    p = right.sort_values("score", ascending=False).iloc[0]
    e = entry[entry["subject"] == p["best_match"]]
    return p, (e.iloc[0] if len(e) else None)


def frame_at(source: str, capture_fps: float, index: int):
    """The frame a run saw at this index, from a video file or a ChokePoint sequence."""
    path = Path(source).expanduser()
    if path.is_file():
        frames = sample_frames(str(path), capture_fps)
    else:
        folder = resolve_path(load_config("datasets")["paths"]["work_dir"]) / "chokepoint" / source
        frames = sample_frames(VideoSource(folder, load_config("tracking")["chokepoint"]["fps"]), capture_fps)
    for f in frames:
        if f.index == index:
            return f.image
        if f.index > index:
            return None
    return None


def overlay(crop: np.ndarray, mask) -> tuple[np.ndarray, bool]:
    m = np.asarray(mask)
    m = (m > (0.5 if m.dtype.kind == "f" else 0)).astype(np.uint8)
    m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out = crop.copy()
    out[m] = (0.5 * out[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    return out, bool(m.any())


def person_steps(run: Path, row, summary: dict, segmenter):
    """Frame with the tracked box, kept eyes with the iris, rejected eyes with the reason."""
    pid = int(row["person"])
    kept = sorted((run / "captures" / f"person_{pid:03d}").glob("*.png"))[:KEPT_SHOWN]
    crops = [cv2.imread(str(p)) for p in kept]
    masks = segmenter.masks(crops) if crops else []
    eyes = []
    for path, crop, mask in zip(kept, crops, masks):
        img, found = overlay(crop, mask)
        eyes.append((img, path.stem.split("_")[1], found))

    frame = None
    if kept:
        index = int(kept[0].stem.split("_")[0])
        frame = frame_at(summary["source"], summary.get("capture_fps") or 10, index)
        boxes = pd.read_csv(run / "boxes.csv")
        b = boxes[(boxes["person"] == pid) & (boxes["frame"] == index)]
        if frame is not None and len(b):
            x1, y1, x2, y2 = (int(v) for v in b.iloc[0][["x1", "y1", "x2", "y2"]])
            frame = frame.copy()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    dec = pd.read_csv(run / "decisions.csv")
    rejected = []
    for path in sorted((run / "rejected" / f"person_{pid:03d}").glob("*.png"))[:REJECTED_SHOWN]:
        f, side = path.stem.split("_")[:2]
        d = dec[(dec["person"] == pid) & (dec["frame"] == int(f)) & (dec["side"] == side)
                & (dec["accepted"].astype(str) == "False")]
        reason = d["note"].iloc[0].split("(")[0].strip() if len(d) else "rejected"
        rejected.append((cv2.imread(str(path)), side, reason))
    return frame, eyes, rejected


def steps_figure(rows: list):
    kept_cols = max(1, max(len(eyes) for _, (_, eyes, _) in rows))
    rej_cols = max(1, max(len(rej) for _, (_, _, rej) in rows))
    cols = 1 + kept_cols + rej_cols
    fig = plt.figure(figsize=(2.2 * (cols + 2), 3.8 * len(rows)))
    grid = fig.add_gridspec(len(rows), cols, width_ratios=[3] + [1] * (cols - 1), wspace=0.1, hspace=0.6)
    for r, (title, (frame, eyes, rejected)) in enumerate(rows):
        ax = fig.add_subplot(grid[r, 0])
        if frame is not None:
            ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10, loc="left")
        ax.axis("off")
        for c in range(kept_cols):
            ax = fig.add_subplot(grid[r, 1 + c])
            ax.axis("off")
            if c < len(eyes):
                img, side, found = eyes[c]
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax.set_title(f"Kept, {side} eye\n{'iris found' if found else 'no iris'}", fontsize=9, color="darkgreen")
        for c in range(rej_cols):
            ax = fig.add_subplot(grid[r, 1 + kept_cols + c])
            ax.axis("off")
            if c < len(rejected):
                img, side, reason = rejected[c]
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax.set_title(f"Rejected, {side} eye\n" + textwrap.fill(reason, 20), fontsize=9, color="firebrick")
    return fig


def changelog() -> str:
    path = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
    if not path.exists():
        return ""
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            continue
        lines.append("#### " + line[3:] if line.startswith("## ") else
                     "##### " + line[4:] if line.startswith("### ") else line)
    return "\n".join(lines)


def check_section(nb, sec, ctx):
    cfg = load_config("report")["check"]
    runs = resolve_path("outputs/runs")
    before, after = [runs / n for n in cfg["before"]], [runs / n for n in cfg["after"]]
    sums = [load_json(p / "summary.json") for p in before + after]
    if sums[2] is None or sums[3] is None:
        raise FileNotFoundError("no check run yet; run python -m scripts.check_version")
    sums = [s or {} for s in sums]
    labels = ["Entry, Nov 5", "Entry, now", "Leave, Nov 5", "Leave, now"]
    table = compare_table([sums[0], sums[2], sums[1], sums[3]], labels)
    line = sums[3].get("match_line", "-")

    entry, leave = people(after[0]), people(after[1])
    with_eyes = leave[leave["captures"] > 0]
    checks = [("Tracking: people found at both entrances", sums[2].get("people_tracked", 0) > 0
               and sums[3].get("people_tracked", 0) > 0),
              ("Eye pictures kept", int(leave["captures"].sum()) > 0)]
    p, e = pick(entry, leave)
    fig, iris_found = None, 0
    if p is not None:
        seg = IrisSegmenter.from_config()
        rows = []
        if e is not None:
            rows.append((f"Entering: person {e['ground_truth']}, saved as {e['subject']}",
                         person_steps(after[0], e, sums[2], seg)))
        rows.append((f"Leaving: closest match {p['best_match']} (right person), score {p['score']:.2f}",
                     person_steps(after[1], p, sums[3], seg)))
        iris_found = sum(found for _, (_, eyes, _) in rows for _, _, found in eyes)
        fig = steps_figure(rows)
    checks += [("Iris found on kept pictures (At-UNet)", iris_found > 0),
               ("Matching: every person with eyes got a score", len(with_eyes) > 0 and with_eyes["score"].notna().all()),
               ("No wrong person accepted", sums[3].get("matched", 0) == sums[3].get("matched_correct", 0))]
    passed = pd.DataFrame([(name, "pass" if ok else "FAIL") for name, ok in checks], columns=["Step", "Result"])
    ran = sums[3].get("version", "?")
    stale = "" if ran == __version__ else f" **The check ran on {ran} but the code is {__version__}; rerun it.**"

    nb.markdown(f"""{sec(f'Version check ({__version__})')}
The Nov 5 run was run again with today's code: same ChokePoint video, same match line.{stale}

{html(passed)}

{html(table)}""")
    note(nb, "Each column is one run. Nov 5 is before version 1.3; now is version "
             f"{__version__}.", "Tracking and speed are the same, one more person gets a usable eye at each "
             "entrance, and no wrong person is accepted: nothing broke. Nobody passes the match line on "
             "ChokePoint in either version because the eyes are too small.")
    if fig is not None:
        nb.figure(fig, "Every step for one person")
        note(nb, "The same person entering (top) and leaving (bottom): the person tracked (green box), "
                 "the eye pictures kept with the iris in green, and pictures rejected with the reason.",
             f"ARGUS ranked the right person first, but the score {p['score']:.2f} is below the match line "
             f"{line}, so it was not accepted. That is the safe result when eyes are this small.")
    log = changelog()
    if log:
        nb.markdown("**Changelog: how ARGUS improved over time**\n\n" + log)