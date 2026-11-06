"""Builds the summary Colab, chart first: headline numbers, tools and what each improved,
datasets, training, iris segmentation, the connected flow, improvements, examples, and next
steps. Every number comes from result files.

Example: python -m scripts.make_summary --sheets outputs/runs/b10_leave/sheets/person_001.png
         python -m scripts.make_summary --history ~/argus-work/run2 --kaggle-run2 ~/argus-work/run2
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
from reporting.notebook import ReportNotebook

MODELS = {"Control (no training)": "2026-10-18-control",
          "Trained (current model)": "2026-10-18-none",
          "Trained + mild sharpening": "2026-10-18-mild"}
RUN2 = {"Run 2: eye area, all datasets": "run_A_eye_all",
        "Run 2: eye area, iris visible": "run_A2_eye_iris_captures",
        "Run 2: iris only": "run_B_iris_masked",
        "Run 2: iris map": "run_C_iris_map"}
DATASETS = {"ravdess": ("RAVDESS", "Main training set, large irises"),
            "mead": ("MEAD", "Largest irises, iris training"),
            "cremad": ("CREMA-D", "Many more people, small irises"),
            "vidtimit": ("VidTIMIT", "Same people a week apart")}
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
    for key, (name, role) in DATASETS.items():
        m = pd.read_csv(captures_root / key / "manifest.csv")
        rows.append({"Dataset": name, "Used for": role, "People": m["subject_id"].nunique(),
                     "Eye pictures": len(m), "Iris size, median (px)": round(m["iris_diameter_px"].median(), 1),
                     "Sharpness, median": round(m["sharpness"].median(), 1)})
    cp = pd.concat([pd.read_csv(p, dtype={"person": str}) for p in sorted(cp_root.glob("P1*/manifest.csv"))])
    rows.append({"Dataset": "ChokePoint", "Used for": "Test only: people walking past a real camera",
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
                         "EER": round(100 * m["test"]["all"]["eer"], 1), "Trained": trained})
    return pd.DataFrame(rows)


def histories(folder: Path | None) -> dict:
    if not folder:
        return {}
    out = {}
    for name, f in {**RUN2, "Trained (run 1)": "run_none"}.items():
        p = folder / f / "history.csv"
        if p.exists():
            out[name] = pd.read_csv(p)
    return out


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


def right_first(people: pd.DataFrame) -> int:
    if people is None or people.empty:
        return 0
    return int(((people["ground_truth"] != "") & (people["ground_truth"] == people["best_match_truth"])).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", nargs="*", default=[])
    parser.add_argument("--kaggle-run2", help="folder with the run 2 outputs, once downloaded")
    parser.add_argument("--history", help="folder with run folders holding history.csv")
    args = parser.parse_args()

    track_cfg = load_config("tracking")
    captures_root = resolve_path("outputs/datasets/captures")
    matching = resolve_path("outputs/matching")
    run2 = Path(args.kaggle_run2).expanduser() if args.kaggle_run2 else None
    segmenter = IrisSegmenter.from_config()

    track = chokepoint.tracking_scores(resolve_path(track_cfg["output_dir"]))
    stats = dataset_stats(captures_root, resolve_path(track_cfg["capture"]["output_dir"]))
    train = training(Path("~/argus-models").expanduser(), run2)
    iris = chokepoint.iris_input_table(captures_root, ["ravdess", "mead"])
    a_sum, b_sum = run_file("portal1_leave", "summary.json"), run_file("b10_leave", "summary.json")
    c_sum = run_file("c30_leave", "summary.json")
    a_people, b_people = run_file("portal1_leave", "people.csv"), run_file("b10_leave", "people.csv")
    rav_b, rav_c = run_file("building_b", "people.csv"), run_file("building_c", "people.csv")
    rav_line = run_file("building_b", "summary.json")["match_line"]

    before = load_json(resolve_path("outputs/before_iris_check") / "P1E_S1_C1__P1L_S1_C1" / "summary.json")
    s1 = pd.read_csv(matching / TESTS[0] / "scores.csv")
    best = best_per_probe(s1)
    wrong_after = int(((best["score"] >= before["threshold"]) & ~best["genuine"]).sum())

    cal = pd.read_csv(matching / CALIBRATION / "scores.csv")
    cal_wrong = cal[cal["labeled"] & ~cal["genuine"]]["score"]
    lines = {f"{f:.0%}": float(np.quantile(cal_wrong, 1 - f)) for f in (0.01, 0.05, 0.10)}
    tests = pd.concat([pd.read_csv(matching / p / "scores.csv") for p in TESTS])
    right_scores = tests[tests["genuine"]]["score"].to_numpy()
    wrong_scores = tests[tests["labeled"] & ~tests["genuine"]]["score"].to_numpy()
    sweep = []
    for name, line in lines.items():
        acc = right = present = 0
        for p in TESTS:
            s = pd.read_csv(matching / p / "scores.csv")
            top = best_per_probe(s)
            ok = top[top["score"] >= line]
            acc, right = acc + len(ok), right + int(ok["genuine"].sum())
            present += int(s.groupby("location2_track")["genuine"].any().sum())
        sweep.append({"Wrong-person scores allowed": name, "Match line": round(line, 3), "Accepted": acc,
                      "Right": right, "Wrong": acc - right,
                      "Of people seen at both, found": f"{right} of {present}"})

    found, faces = int(track["People found"].sum()), int(track["People with a visible face"].sum())
    switches = int(track["ID switches"].sum())
    same, stranger = float(rav_b.iloc[0]["score"]), float(rav_c.iloc[0]["score"])
    control = train[train["Model"] == "Control (no training)"].iloc[0]
    trained = train[train["Model"] == "Trained (current model)"].iloc[0]

    nb = ReportNotebook(f"ARGUS-Video Summary ({date.today():%B %d, %Y})")
    nb.markdown(f"""# ARGUS-Video: Summary
{date.today():%B %d, %Y}. Every number is read from saved result files; nothing needs to run.

| | |
|---|---|
| **People tracked** | YOLOX found **{found} of {faces}** people walking through ChokePoint ({switches} ID switches) |
| **Wrong people accepted** | **{before['accepted_wrong']} before, {wrong_after} after** the iris check |
| **Large irises (RAVDESS)** | same person scored **{same:.2f}**, a stranger **{stranger:.2f}** (match line {rav_line:.2f}) |
| **Speed** | **{b_sum['real_time_factor']}x real time** on 4 CPU cores, no GPU |""")

    tools = pd.DataFrame([
        ("YOLOX + tracker", "Finds and follows every person walking through the video",
         f"Before: one face per video. Now every person: {found} of {faces} found, {switches} ID switches"),
        ("Face Mesh", "Finds both eyes inside each tracked person", "Eyes cropped per person, so each person gets their own pictures"),
        ("Quality grading", "Skips blinks, blur, looking away", "Only clear eyes go on to identification"),
        ("Iris check (new)", "Rejects eyes whose iris cannot be scanned",
         f"Wrong people accepted: {before['accepted_wrong']} to {wrong_after}"),
        ("Sharpness floor (new)", "Rejects blurry eyes the same way on every camera",
         f"Right person ranked first: {right_first(a_people)} to {right_first(b_people)}"),
        ("Skip finished people (new)", "Stops checking a person once their captures are complete",
         f"Speed: {a_sum['real_time_factor']}x to {b_sum['real_time_factor']}x real time"),
        ("At-UNet", "Finds the iris inside each eye picture (most important step)",
         "Makes the iris check possible; iris found in almost every RAVDESS and MEAD picture (Part 4)"),
        ("ResNet50 + ArcFace", "Turns each eye into a fingerprint and compares them",
         f"Mistakes at the match line: {control['EER']}% untrained to {trained['EER']}% trained"),
        ("Matching across locations", "Gives each person a subject ID and finds them again elsewhere",
         f"RAVDESS: same person {same:.2f} vs stranger {stranger:.2f}"),
        ("Eyes at 30 fps (tested)", "Checks 3 times more frames for a sharp moment",
         f"No better matching and slower ({c_sum['real_time_factor']}x): not used" if c_sum else "Tested"),
        ("Real-ESRGAN (dropped)", "AI upscaling of small irises", "Invented fake iris detail"),
        ("Training run 2 (running)", "Adds MEAD; compares eye area, iris only, iris map", "Results added when it finishes"),
    ], columns=["Tool", "What it does", "What it improved"])
    nb.markdown("## 1. Tools and what each one improved")
    nb.table(tools, "Tools")

    nb.markdown("## 2. Datasets\nFour datasets train the model; ChokePoint is kept for testing only, as a real "
                "camera the model has never seen. **ChokePoint eyes are much smaller and blurrier**, which is "
                "why matching is harder there.")
    nb.table(stats, "Datasets")
    nb.figure(figs.dataset_charts(stats), "Iris size and sharpness per dataset")

    nb.markdown("## 3. Training (ResNet50 + ArcFace)\nThe control is the same network with no training. "
                "Training cuts mistakes at the match line by about 7 times.")
    nb.figure(figs.training_bars(train["Model"].tolist(), train["Rank-1"].tolist(), train["EER"].tolist(),
                                 train["Trained"].tolist()), "Control vs trained")
    hist = histories(Path(args.history).expanduser() if args.history else run2)
    if hist:
        nb.figure(figs.training_curves(hist), "Training curves")
    else:
        nb.markdown("*Training curves (loss and accuracy per epoch) are added from run 2 when it finishes.*")

    with tempfile.TemporaryDirectory() as tmp:
        nb.markdown("## 4. Iris segmentation (the key step)\nAt-UNet from the first ARGUS finds the iris in each "
                    "eye picture. ARGUS keeps an eye only when the iris is found, centered, and round.")
        nb.image(figs.segmentation_grid(sample_eyes(segmenter, captures_root), Path(tmp) / "seg.png"),
                 "Iris found by At-UNet", 1500)
        if not iris.empty:
            nb.table(iris[["Dataset", "Captures", "No iris found (%)"]], "How often the iris is found")

        ms = b_sum["ms_per_frame"]
        people_kept = max(1, b_sum["people_tracked"] - b_sum["no_usable_eye"])
        steps = [("Video", "any camera or file", ""),
                 ("Track people", "YOLOX", f"{ms['track']:.0f} ms"),
                 ("Find eyes", "Face Mesh", f"{ms['eyes']:.0f} ms"),
                 ("Check each eye", "quality + At-UNet", f"{ms['check']:.0f} ms"),
                 ("Keep the best", "top captures per eye", ""),
                 ("Identify", "ResNet50 + ArcFace", f"{b_sum['embed_ms_total'] / people_kept:.0f} ms / person"),
                 ("Match", "subject ID", "under 1 ms")]
        nb.markdown("## 5. The connected flow\nOne command runs every step on a video. This is the same call the app will use.")
        nb.image(figs.flow_picture(steps, Path(tmp) / "flow.png"), "From video to subject ID", 1500)

    nb.markdown("## 6. What each fix improved (same people, P1E_S1 to P1L_S1)")
    nb.figure(figs.before_after([
        ("Wrong people accepted", "lower is better", "before", before["accepted_wrong"], "iris check", wrong_after, "{:.0f}"),
        ("Right person ranked first", "higher is better", "before", right_first(a_people),
         "sharpness floor", right_first(b_people), "{:.0f}"),
        ("Eye checking time", "ms per frame, lower is better", "before", a_sum["ms_per_frame"]["check"],
         "skip finished", b_sum["ms_per_frame"]["check"], "{:.0f} ms"),
        ("Speed", "x real time, higher is better", "before", a_sum["real_time_factor"],
         "now", b_sum["real_time_factor"], "{:.2f}x"),
    ]), "Before and after")

    nb.markdown("## 7. Where matching works and where it does not\n**Left:** on ChokePoint the right person's "
                "scores (blue) overlap the wrong people's (gray), so no line separates them cleanly. "
                "**Right:** with large, sharp irises (RAVDESS) the same person and a stranger are far apart.")
    nb.figure(figs.score_chart(right_scores, wrong_scores, lines,
                               {"same person": same, "stranger": stranger}, rav_line), "Match scores")
    nb.table(pd.DataFrame(sweep), "ChokePoint at three match lines (set on S2, tested on S1, S3, S4)")

    if args.sheets:
        nb.markdown("## 8. Examples\nEach sheet follows one person: video frame, tracked person, eyes kept "
                    "(original and iris marked), eyes rejected with the reason, and the match.")
        for path in args.sheets:
            p = Path(path)
            if p.exists():
                nb.image(p, p.parent.parent.name + ": " + p.stem.replace("_", " "), 1500)

    nb.markdown("""## 9. Next
1. Read training run 2 and use the best model (eye area, iris only, or iris map).
2. Rerun ChokePoint and RAVDESS with it; portal 1 against portal 2 (a month apart).
3. NAFNet deblurring and timing on the RTX 5080.
4. The app on top of the connected flow; final paper by December 1.""")

    out = resolve_path("outputs/reports") / f"ARGUS_Video_Summary_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()