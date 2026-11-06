"""Builds the summary Colab, chart first: progress over time, the key tools, datasets with
their strengths and weaknesses, improvements with a then-and-now video, where matching works,
examples, and next steps. Every number comes from result files or earlier report notebooks.

Example: python -m scripts.make_summary --sheets outputs/runs/b10_leave/sheets/person_001.png
         python -m scripts.make_summary --kaggle-run2 ~/argus-work/run2
"""

import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from reporting import chokepoint
from reporting import summary_figures as figs
from reporting.history import key_numbers
from reporting.media import compact_video
from reporting.notebook import ReportNotebook

MODELS = {"Control (no training)": "2026-10-18-control",
          "Trained (current model)": "2026-10-18-none",
          "Trained + mild sharpening": "2026-10-18-mild"}
RUN2 = {"Run 2: eye area, all datasets": "run_A_eye_all",
        "Run 2: eye area, iris visible": "run_A2_eye_iris_captures",
        "Run 2: iris only": "run_B_iris_masked",
        "Run 2: iris map": "run_C_iris_map"}
DATASETS = {
    "ravdess": ("RAVDESS", "Facing the camera, studio light, large sharp irises",
                "Only 24 people, one session, acted emotions"),
    "mead": ("MEAD", "Largest irises, several camera angles", "48 people, studio only, very large files"),
    "cremad": ("CREMA-D", "91 people, many sentences", "Small irises, lower resolution, mixed lighting"),
    "vidtimit": ("VidTIMIT", "Same people recorded a week apart (real re-identification)",
                 "Small irises, low resolution, 43 people"),
}
CHOKEPOINT = ("ChokePoint", "Real people walking past real cameras; same people at two entrances",
              "Tiny, blurry irises; people look down and move; never facing the camera for long")
CALIBRATION = "P1E_S2_C2__P1L_S2_C2"
TESTS = ["P1E_S1_C1__P1L_S1_C1", "P1E_S3_C3__P1L_S3_C3", "P1E_S4_C1__P1L_S4_C1"]


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def run_file(location: str, name: str):
    path = resolve_path("outputs/runs") / location / name
    if not path.exists():
        return None
    return load_json(path) if name.endswith(".json") else pd.read_csv(path, dtype=str).fillna("")


def dataset_stats(captures_root: Path, cp_root: Path) -> pd.DataFrame:
    rows = []
    for key, (name, good, weak) in DATASETS.items():
        m = pd.read_csv(captures_root / key / "manifest.csv")
        rows.append({"Dataset": name, "Strength": good, "Weakness": weak, "People": m["subject_id"].nunique(),
                     "Eye pictures": len(m), "Iris size, median (px)": round(m["iris_diameter_px"].median(), 1),
                     "Sharpness, median": round(m["sharpness"].median(), 1)})
    cp = pd.concat([pd.read_csv(p, dtype={"person": str}) for p in sorted(cp_root.glob("P1*/manifest.csv"))])
    rows.append({"Dataset": CHOKEPOINT[0], "Strength": CHOKEPOINT[1], "Weakness": CHOKEPOINT[2],
                 "People": cp["person"].dropna().nunique(), "Eye pictures": len(cp),
                 "Iris size, median (px)": round(cp["iris_diameter_px"].median(), 1),
                 "Sharpness, median": round(cp["sharpness"].median(), 1)})
    return pd.DataFrame(rows)


def training(models_root: Path, run2: Path | None) -> pd.DataFrame:
    rows = []
    sources = [(n, models_root / f / "metrics.json", f != MODELS["Control (no training)"]) for n, f in MODELS.items()]
    if run2:
        sources += [(n, run2 / f / "metrics.json", True) for n, f in RUN2.items()]
    for name, path, trained in sources:
        m = load_json(path)
        if m:
            rows.append({"Model": name, "Rank-1": round(100 * m["test"]["all"]["rank1"], 1),
                         "EER": round(100 * m["test"]["all"]["eer"], 1), "Trained": trained,
                         "Epoch": m.get("best_epoch"), "Train people": m.get("train", {}).get("subjects"),
                         "Train pictures": m.get("train", {}).get("captures")})
    return pd.DataFrame(rows)


def histories(folder: Path | None) -> dict:
    if not folder:
        return {}
    return {n: pd.read_csv(folder / f / "history.csv") for n, f in RUN2.items() if (folder / f / "history.csv").exists()}


def sample_eyes(segmenter, captures_root: Path, n: int = 3) -> list:
    rows = []
    for key in ("ravdess", "mead"):
        m = pd.read_csv(captures_root / key / "manifest.csv")
        pick = m[m["grade"] == "high"].sample(n, random_state=4)
        crops = [cv2.imread(str(captures_root / key / p)) for p in pick["path"]]
        rows.append((DATASETS[key][0], list(zip(crops, segmenter.masks(crops)))))
    cp = sorted((resolve_path("outputs/runs") / "b10_leave" / "captures").glob("person_*/*_0.png"))[:n]
    if cp:
        crops = [cv2.imread(str(p)) for p in cp]
        rows.append(("ChokePoint", list(zip(crops, segmenter.masks(crops)))))
    return rows


def best_per_probe(s: pd.DataFrame) -> pd.DataFrame:
    return s.sort_values("score").groupby("location2_track").tail(1)


def right_first(people) -> int:
    if people is None or people.empty:
        return 0
    return int(((people["ground_truth"] != "") & (people["ground_truth"] == people["best_match_truth"])).sum())


def rank1_run(entry, leave) -> float:
    """Share of people kept at both locations whose best match is the right person."""
    if entry is None or leave is None:
        return 0.0
    enrolled = set(entry[(entry["captures"] != "0") & (entry["ground_truth"] != "")]["ground_truth"])
    present = leave[(leave["captures"] != "0") & leave["ground_truth"].isin(enrolled)]
    return round(100 * right_first(present) / len(present), 1) if len(present) else 0.0


def add_video(nb, path: Path, caption: str):
    if path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            nb.video(compact_video(path, Path(tmp) / path.name, 720), caption)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", nargs="*", default=[])
    parser.add_argument("--kaggle-run2", help="folder with the run 2 outputs, once downloaded")
    args = parser.parse_args()

    track_cfg = load_config("tracking")
    captures_root = resolve_path("outputs/datasets/captures")
    matching = resolve_path("outputs/matching")
    reports = resolve_path("outputs/reports")
    run2 = Path(args.kaggle_run2).expanduser() if args.kaggle_run2 else None
    segmenter = IrisSegmenter.from_config()

    track = chokepoint.tracking_scores(resolve_path(track_cfg["output_dir"]))
    stats = dataset_stats(captures_root, resolve_path(track_cfg["capture"]["output_dir"]))
    train = training(Path("~/argus-models").expanduser(), run2)
    iris = chokepoint.iris_input_table(captures_root, ["ravdess", "mead"])
    k22 = key_numbers(reports / "ARGUS_Video_Progress_2026-10-22.ipynb")
    k30 = key_numbers(reports / "ARGUS_Video_Progress_2026-10-30.ipynb")
    a_sum, b_sum = run_file("portal1_leave", "summary.json"), run_file("b10_leave", "summary.json")
    a_people, b_people = run_file("portal1_leave", "people.csv"), run_file("b10_leave", "people.csv")
    b_entry = run_file("b10_entry", "people.csv")
    rav_b, rav_c = run_file("building_b", "people.csv"), run_file("building_c", "people.csv")
    rav_line = run_file("building_b", "summary.json")["match_line"]

    before = load_json(resolve_path("outputs/before_iris_check") / "P1E_S1_C1__P1L_S1_C1" / "summary.json")
    after = load_json(matching / TESTS[0] / "summary.json")
    best = best_per_probe(pd.read_csv(matching / TESTS[0] / "scores.csv"))
    wrong_after = int(((best["score"] >= before["threshold"]) & ~best["genuine"]).sum())

    cal = pd.read_csv(matching / CALIBRATION / "scores.csv")
    cal_wrong = cal[cal["labeled"] & ~cal["genuine"]]["score"]
    lines = {f"{f:.0%}": float(np.quantile(cal_wrong, 1 - f)) for f in (0.01, 0.05, 0.10)}
    tests = pd.concat([pd.read_csv(matching / p / "scores.csv") for p in TESTS])
    right_scores = tests[tests["genuine"]]["score"].to_numpy()
    wrong_scores = tests[tests["labeled"] & ~tests["genuine"]]["score"].to_numpy()

    found, faces = int(track["People found"].sum()), int(track["People with a visible face"].sum())
    switches = int(track["ID switches"].sum())
    same, stranger = float(rav_b.iloc[0]["score"]), float(rav_c.iloc[0]["score"])
    control = train[train["Model"] == "Control (no training)"].iloc[0]
    trained = train[train["Model"] == "Trained (current model)"].iloc[0]

    nb = ReportNotebook(f"ARGUS-Video Summary ({date.today():%B %d, %Y})")
    nb.markdown(f"""# ARGUS-Video: Summary
{date.today():%B %d, %Y}. Every number is read from saved results or earlier reports; nothing needs to run.

| | |
|---|---|
| **People tracked** | YOLOX found **{found} of {faces}** people walking through ChokePoint ({switches} ID switches) |
| **Identification** | right person first **{trained['Rank-1']}%** on people never seen in training |
| **Wrong people accepted** | **{before['accepted_wrong']} before, {wrong_after} after** the iris check |
| **Large irises (RAVDESS)** | same person **{same:.2f}**, stranger **{stranger:.2f}** (match line {rav_line:.2f}) |
| **Speed** | **{b_sum['real_time_factor']}x real time** on 4 CPU cores, no GPU |""")

    milestones = [
        ("Oct 18", "Model trained", f"right person first {control['Rank-1']}% to {trained['Rank-1']}%"),
        ("Oct 22", "Iris segmentation", k22.get("Iris segmentation: mask on the iris", "") + " of the iris found"),
        ("Oct 22", "First person tracking", k22.get("Person tracking (ChokePoint)", "")),
        ("Oct 30", "Tracking scored", k30.get("Person tracking (ChokePoint, ground truth)", "")),
        ("Oct 30", "First matching across places", f"Rank-1 {k30.get('Matching across locations (Rank-1)', '')}, "
                                                    f"{before['accepted_wrong']} wrong accepted"),
        ("Nov 5", "Iris check", f"wrong accepted {before['accepted_wrong']} to {wrong_after}"),
        ("Nov 5", "Connected run", f"{found} of {faces} people tracked, {b_sum['real_time_factor']}x real time"),
    ]
    nb.markdown("## 1. Progress over time")
    nb.figure(figs.timeline(milestones), "Timeline")
    nb.figure(figs.stage_lines([
        ("Wrong people accepted (ChokePoint S1)", "lower is better",
         ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [before["accepted_wrong"], wrong_after, b_sum["matched"] - b_sum["matched_correct"]], "{:.0f}"),
        ("Right person ranked first (ChokePoint S1, %)", "higher is better",
         ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [100 * before["rank1_raw"], 100 * after["rank1"], rank1_run(b_entry, b_people)], "{:.0f}%"),
    ]), "Getting better")

    nb.markdown(f"""## 2. The key tools
**YOLOX (people tracking).** Finds every person in each frame; our tracker links them into one ID per
person as they walk. We use the official pretrained YOLOX-S (trained by Megvii on everyday photos, not
retrained by us); we built the tracker, the handling of ChokePoint's recording gaps, and the scoring
against ground truth.""")
    groups = track.assign(Group=track["Sequence"].str[:3].map(
        {"P1E": "Portal 1, entering", "P1L": "Portal 1, leaving", "P2E": "Portal 2, entering", "P2L": "Portal 2, leaving"}))
    cov = groups.groupby("Group")["Face frames with a track (%)"].mean().round(1)
    nb.figure(figs.tracking_bars(cov.index.tolist(), cov.tolist(),
                                 f"{len(track)} sequences: {found} of {faces} people found, {switches} ID switches"),
              "YOLOX tracking")
    nb.markdown(f"""**ResNet50 + ArcFace (identification).** Turns each eye picture into 512 numbers, like a
fingerprint. ArcFace training pulls pictures of the same person together and pushes different people
apart, so matching is just comparing fingerprints. We started from ImageNet weights and trained it on a
Kaggle GPU on **{int(trained['Train pictures'] or 0):,} eye pictures of {int(trained['Train people'] or 0)} people**
(best at epoch {trained['Epoch']}). The control is the same network with no training.""")
    nb.figure(figs.training_bars(train["Model"].tolist(), train["Rank-1"].tolist(), train["EER"].tolist(),
                                 train["Trained"].tolist()), "Control vs trained")
    hist = histories(run2)
    if hist:
        nb.figure(figs.training_curves(hist), "Training curves")
    else:
        nb.markdown("*Training curves per epoch are added from run 2 when it finishes.*")

    nb.markdown("**At-UNet (iris segmentation, the key step).** Trained in the first ARGUS project on still "
                "iris images and reused unchanged. It finds the iris inside each eye picture; ARGUS keeps an "
                "eye only when the iris is found, centered, and round.")
    with tempfile.TemporaryDirectory() as tmp:
        nb.image(figs.segmentation_grid(sample_eyes(segmenter, captures_root), Path(tmp) / "seg.png"),
                 "Iris found by At-UNet", 1500)
    if not iris.empty:
        nb.figure(figs.iris_found_bars(iris["Dataset"].str.upper().tolist(),
                                       (100 - iris["No iris found (%)"].astype(float)).round(1).tolist()), "Iris found")

    nb.markdown("## 3. Datasets: strengths and weaknesses\nResults depend mostly on **how big and how sharp "
                "the iris is**. RAVDESS and MEAD have large, sharp irises, so iris identification works there. "
                "ChokePoint is the real-world case, with tiny, blurry irises, which is why it is the hardest.")
    nb.table(stats[["Dataset", "Strength", "Weakness", "People", "Eye pictures"]], "Datasets")
    nb.figure(figs.dataset_charts(stats), "Iris size and sharpness")

    nb.markdown("## 4. What each fix improved (same people, P1E_S1 to P1L_S1)")
    nb.figure(figs.before_after([
        ("Wrong people accepted", "lower is better", "before", before["accepted_wrong"], "iris check", wrong_after, "{:.0f}"),
        ("Right person ranked first", "people, higher is better", "before", right_first(a_people),
         "sharpness floor", right_first(b_people), "{:.0f}"),
        ("Eye checking time", "ms per frame, lower is better", "before", a_sum["ms_per_frame"]["check"],
         "skip finished", b_sum["ms_per_frame"]["check"], "{:.0f} ms"),
        ("Speed", "x real time, higher is better", "before", a_sum["real_time_factor"],
         "now", b_sum["real_time_factor"], "{:.2f}x"),
    ]), "Before and after")
    nb.markdown("**Then (Oct 30):** the old demo kept eyes that were blurry or had no visible iris.")
    add_video(nb, resolve_path("outputs/demo/chokepoint_P1E_S1_C1/what_argus_sees.mp4"), "Then: Oct 30 demo")
    nb.markdown("**Now:** the same scene through the connected run. Green boxes have a scannable eye; red text "
                "shows why an eye was rejected; the side shows the eyes kept with the iris marked.")
    add_video(nb, resolve_path("outputs/runs/b10_entry/video.mp4"), "Now: connected run")

    nb.markdown("## 5. Where matching works and where it does not\n**Left:** on ChokePoint the right person's "
                "scores (blue) overlap the wrong people's (gray), so no line separates them cleanly. "
                "**Right:** with large, sharp irises (RAVDESS) the same person and a stranger are far apart.")
    nb.figure(figs.score_chart(right_scores, wrong_scores, lines, {"same person": same, "stranger": stranger},
                               rav_line), "Match scores")

    if args.sheets:
        nb.markdown("## 6. Examples\nEach sheet follows one person: video frame, tracked person, eyes kept "
                    "(original and iris marked), eyes rejected with the reason, and the match.")
        for path in args.sheets:
            p = Path(path)
            if p.exists():
                nb.image(p, p.parent.parent.name + ": " + p.stem.replace("_", " "), 1500)

    nb.markdown("""## 7. Next
1. Read training run 2 and use the best model (eye area, iris only, or iris map).
2. Rerun ChokePoint and RAVDESS with it; portal 1 against portal 2 (a month apart).
3. NAFNet deblurring and timing on the RTX 5080.
4. The app on top of the connected run; final paper by December 1.""")

    out = reports / f"ARGUS_Video_Summary_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()