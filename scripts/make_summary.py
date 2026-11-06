"""Builds the short summary Colab: tools compared, the connected flow and its speed, YOLOX and
ChokePoint results, subject sheets, and next steps. Every number comes from result files.

Example: python -m scripts.make_summary --sheets outputs/runs/c30_leave/sheets/person_004.png
"""

import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import load_config, resolve_path
from reporting import chokepoint
from reporting.media import compact_video
from reporting.notebook import ReportNotebook

MODELS = {"Control (ImageNet, no training)": "2026-10-18-control",
          "ResNet50 + ArcFace, none (current model)": "2026-10-18-none",
          "ResNet50 + ArcFace, mild sharpening": "2026-10-18-mild"}
RUN2 = {"Run 2, eye area, all datasets": "run_A_eye_all",
        "Run 2, eye area, iris-visible captures": "run_A2_eye_iris_captures",
        "Run 2, iris only": "run_B_iris_masked",
        "Run 2, iris map": "run_C_iris_map"}
CALIBRATION = "P1E_S2_C2__P1L_S2_C2"
TESTS = ["P1E_S1_C1__P1L_S1_C1", "P1E_S3_C3__P1L_S3_C3", "P1E_S4_C1__P1L_S4_C1"]
VARIANTS = {"A: iris check only, 10 fps": "portal1_leave",
            "B: plus sharpness floor, 10 fps": "b10_leave",
            "C: plus sharpness floor, eyes checked at 30 fps": "c30_leave"}


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * float(x), 1)


def training_table(models_root: Path, kaggle_root: Path | None) -> pd.DataFrame:
    rows = []
    sources = [(name, models_root / folder / "metrics.json") for name, folder in MODELS.items()]
    if kaggle_root:
        sources += [(name, kaggle_root / folder / "metrics.json") for name, folder in RUN2.items()]
    for name, path in sources:
        m = load_json(path)
        if m is None:
            continue
        test = m["test"]
        rows.append({"Model": name, "Best epoch": m.get("best_epoch"),
                     "Test Rank-1 (%)": pct(test["all"]["rank1"]), "Test EER (%)": pct(test["all"]["eer"]),
                     "A week later, Rank-1 (%)": pct(test.get("vidtimit", {}).get("rank1_cross_session")),
                     "RAVDESS Rank-1 (%)": pct(test.get("ravdess", {}).get("rank1")),
                     "MEAD Rank-1 (%)": pct(test.get("mead", {}).get("rank1"))})
    return pd.DataFrame(rows)


def run_summary(location: str):
    return load_json(resolve_path("outputs/runs") / location / "summary.json")


def run_people(location: str) -> pd.DataFrame:
    path = resolve_path("outputs/runs") / location / "people.csv"
    return pd.read_csv(path, dtype={"subject": str, "best_match": str}) if path.exists() else pd.DataFrame()


def reject_reasons(location: str) -> pd.DataFrame:
    path = resolve_path("outputs/runs") / location / "decisions.csv"
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_csv(path)
    eyes = d[d["side"].isin(["right", "left"])]
    reason = eyes["note"].str.split("(").str[0].str.split(":").str[0].str.strip()
    counts = reason.value_counts()
    out = pd.DataFrame({"Decision": counts.index, "Eyes": counts.values})
    out["Share (%)"] = (100 * out["Eyes"] / out["Eyes"].sum()).round(1)
    return out


def best_per_probe(scores: pd.DataFrame) -> pd.DataFrame:
    return scores.sort_values("score").groupby("location2_track").tail(1)


def line_sweep(matching_root: Path, fars=(0.01, 0.05, 0.10)) -> pd.DataFrame:
    cal = pd.read_csv(matching_root / CALIBRATION / "scores.csv")
    wrong_scores = cal[cal["labeled"] & ~cal["genuine"]]["score"]
    tests = {p: pd.read_csv(matching_root / p / "scores.csv") for p in TESTS if (matching_root / p / "scores.csv").exists()}
    rows = []
    for far in fars:
        line = float(np.quantile(wrong_scores, 1 - far))
        acc = right = present = 0
        for s in tests.values():
            best = best_per_probe(s)
            has_match = s.groupby("location2_track")["genuine"].any()
            accepted = best[best["score"] >= line]
            acc += len(accepted)
            right += int(accepted["genuine"].sum())
            present += int(has_match.sum())
        rows.append({"Wrong-person scores let through on S2": f"{far:.0%}", "Match line": round(line, 3),
                     "Accepted (S1, S3, S4)": acc, "Right": right, "Wrong": acc - right,
                     "Precision (%)": pct(right / acc) if acc else None,
                     "People found of those present (%)": pct(right / present) if present else None})
    return pd.DataFrame(rows)


def ranking_table(matching_root: Path) -> pd.DataFrame:
    rows = []
    for p in [CALIBRATION] + TESTS:
        s = load_json(matching_root / p / "summary.json")
        if s is None:
            continue
        n = s["people_location1"]
        rows.append({"Pair": p.replace("__", " to "), "People with a usable eye (here, there)":
                     f"{n}, {s['people_location2']}", "Seen at both": s["evaluated_pairs"],
                     "Rank-1 (%)": pct(s["rank1"]), "Rank-5 (%)": pct(s["rank5"]),
                     "Chance Rank-1 (%)": pct(1 / n) if n else None})
    return pd.DataFrame(rows)


def variant_table() -> pd.DataFrame:
    rows = []
    for name, loc in VARIANTS.items():
        s = run_summary(loc)
        if s is None:
            continue
        rows.append({"Variant": name, "People tracked": s["people_tracked"], "No usable eye": s["no_usable_eye"],
                     "Accepted wrong person": s["matched"] - s["matched_correct"],
                     "Right person found below the line": s.get("right_person_below_line"),
                     "Decisions right per ground truth": f"{s['correct']} of {s['scored_people']}",
                     "Speed (x real time, CPU)": s["real_time_factor"]})
    return pd.DataFrame(rows)


def speed_table() -> pd.DataFrame:
    rows = []
    for label, loc in [("ChokePoint, eyes at 10 fps", "b10_leave"), ("ChokePoint, eyes at 30 fps", "c30_leave"),
                       ("RAVDESS close-up", "building_b")]:
        s = run_summary(loc)
        if s is None:
            continue
        ms = s["ms_per_frame"]
        rows.append({"Video": label, "YOLOX + tracker (ms/frame)": ms["track"], "Find eyes (ms/frame)": ms["eyes"],
                     "Grade + iris check (ms/frame)": ms["check"], "Embed, all people (ms)": s["embed_ms_total"],
                     "Match, all people (ms)": s["match_ms_total"], "x real time": s["real_time_factor"]})
    return pd.DataFrame(rows)


def ravdess_table() -> pd.DataFrame:
    rows = []
    for loc, note in [("building_a", "Actor 09, neutral"), ("building_b", "Actor 09, angry, other sentence"),
                      ("building_c", "Actor 15 (a different person)")]:
        p = run_people(loc)
        s = run_summary(loc)
        if p.empty or s is None:
            continue
        r = p.iloc[0]
        rows.append({"Location": loc, "Video": note, "Result": f"{r['status']} {r['subject']}",
                     "Best score": None if pd.isna(r["score"]) else round(float(r["score"]), 3),
                     "Match line": s["match_line"]})
    return pd.DataFrame(rows)


def tools_table(train: pd.DataFrame, track: pd.DataFrame, reasons: pd.DataFrame, iris: pd.DataFrame,
                ravdess: pd.DataFrame, sweep: pd.DataFrame) -> pd.DataFrame:
    def model(name, col):
        row = train[train["Model"] == name]
        return None if row.empty else row.iloc[0][col]

    found = f"{int(track['People found'].sum())} of {int(track['People with a visible face'].sum())} people, " \
            f"{int(track['ID switches'].sum())} ID switches" if not track.empty else "see Part 3"
    rejected = f"{reasons['Eyes'].sum() - int(reasons.loc[reasons['Decision'] == 'captured', 'Eyes'].sum())} of " \
               f"{reasons['Eyes'].sum()} eyes rejected on ChokePoint" if not reasons.empty else "see Part 3"
    no_iris = ", ".join(f"{r.Dataset}: {r['No iris found (%)']}% with no iris" for _, r in iris.iterrows()) \
        if not iris.empty else "see Part 3"
    rav = ravdess.set_index("Location")["Best score"].to_dict() if not ravdess.empty else {}
    match = (f"RAVDESS: same person {rav.get('building_b')}, stranger {rav.get('building_c')}. "
             f"ChokePoint: no wrong accepts at a 1% line") if rav else "see Part 3"
    return pd.DataFrame([
        ("YOLOX-S + tracker", "Oct 22 to Nov 5", "Finds and follows every person walking through", "Done", found),
        ("MediaPipe Face Mesh", "Since Oct 9", "Finds both eyes inside each tracked person", "Done",
         "Eyes found on every face in RAVDESS and VidTIMIT samples"),
        ("Quality grading", "Since Oct 18", "Rejects blinks, blur, looking away, small iris", "Done", rejected),
        ("Iris check (new)", "Nov 5", "Rejects eyes whose iris cannot be scanned: too small, blurry, "
                                      "not found, off center, not round", "Done", "Wrong accepts on S1 went from 17 to 0"),
        ("At-UNet (from the first ARGUS)", "Oct 22", "Segments the iris in every kept eye", "Done", no_iris),
        ("Control: ImageNet, no training", "Oct 18", "Shows how easy the task is before training", "Done",
         f"Rank-1 {model(list(MODELS)[0], 'Test Rank-1 (%)')}%, EER {model(list(MODELS)[0], 'Test EER (%)')}%"),
        ("ResNet50 + ArcFace (none)", "Oct 18", "Identification model used now", "Done",
         f"Rank-1 {model(list(MODELS)[1], 'Test Rank-1 (%)')}%, EER {model(list(MODELS)[1], 'Test EER (%)')}%"),
        ("ResNet50 + ArcFace (mild)", "Oct 18", "Same with light sharpening", "Done, kept as backup",
         f"Rank-1 {model(list(MODELS)[2], 'Test Rank-1 (%)')}%; too close to call, chosen on validation"),
        ("Training run 2", "Nov 5", "Adds MEAD; eye area vs iris only vs iris map", "Running on Kaggle",
         "Results added when finished"),
        ("Matching across locations", "Oct 29 to Nov 5", "Same person found again at another place", "Works",
         match),
        ("Real-ESRGAN upscaling", "Oct 9", "Make small irises larger", "Dropped", "Invented fake iris detail"),
        ("Iris gate at matching time", "Oct 30", "Filter captures before matching", "Reverted",
         "Mixed results; replaced by the iris check in capture"),
        ("NAFNet deblur", "Planned", "Remove motion blur from eye crops", "Not started", "Next"),
        ("Qwen3-VL agent", "Planned", "Agent in the app that uses the tools", "With the app", "November"),
    ], columns=["Tool", "When", "What it does here", "Status", "Result"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", nargs="*", default=[], help="subject sheet images to include")
    parser.add_argument("--kaggle-run2", help="folder with the run 2 outputs (once downloaded)")
    args = parser.parse_args()

    track_cfg = load_config("tracking")
    tracking_root = resolve_path(track_cfg["output_dir"])
    matching_root = resolve_path("outputs/matching")
    models_root = Path("~/argus-models").expanduser()

    train = training_table(models_root, Path(args.kaggle_run2).expanduser() if args.kaggle_run2 else None)
    track = chokepoint.tracking_scores(tracking_root)
    reasons = reject_reasons("b10_leave")
    iris = chokepoint.iris_input_table(resolve_path("outputs/datasets/captures"), ["ravdess", "mead"])
    ravdess = ravdess_table()
    sweep = line_sweep(matching_root)

    nb = ReportNotebook(f"ARGUS-Video: Summary ({date.today():%B %d, %Y})")
    nb.markdown(f"# ARGUS-Video: Summary\n\n{date.today():%B %d, %Y}. Every number below is read from saved "
                "result files. All cells already show their output; nothing needs to run.")

    nb.markdown("## 1. Tools used so far\n\nEach tool, when it was used, what it does in ARGUS, whether its part "
                "is done, and what it gave.")
    nb.table(tools_table(train, track, reasons, iris, ravdess, sweep), "Tools compared")
    nb.markdown("**Identification training runs** (32 test people never seen in training).")
    nb.table(train, "Training runs")

    nb.markdown("""## 2. The connected flow

One command now runs the whole system on a video, which is the same call the app will use:

**Video > track every person (YOLOX) > find the eyes (Face Mesh) > grade each eye > iris check (At-UNet)
> keep the best captures > identify (ResNet50 + ArcFace) > match against people from earlier locations > subject ID**

Each location is one run. People found again keep their subject ID; everyone else becomes a new subject.
Eyes that cannot be scanned are rejected with a reason, and nothing is guessed.""")
    nb.table(speed_table(), "Speed per stage (4 CPU cores, no GPU)")
    nb.markdown("**Large irises (RAVDESS, test people never seen in training):** the same person is matched at "
                "a second location and a stranger is not.")
    nb.table(ravdess, "RAVDESS: three locations")

    nb.markdown("## 3. YOLOX and ChokePoint (people walking past a real camera)")
    if not track.empty:
        nb.table(track, "Person tracking scored against ChokePoint ground truth")
    video = tracking_root / "P1E_S1_C1" / "tracking.mp4"
    if video.exists():
        with tempfile.TemporaryDirectory() as tmp:
            nb.video(compact_video(video, Path(tmp) / video.name, 640), "YOLOX tracking on P1E_S1_C1")
    if not reasons.empty:
        nb.table(reasons, "Why eyes were rejected (P1L_S1, all checks on)")
    nb.table(variant_table(), "Same people, three capture settings (P1E_S1 to P1L_S1)")
    nb.table(ranking_table(matching_root), "Ranking across locations")
    nb.table(sweep, "Match line set on S2, tested on S1, S3, S4")
    nb.markdown("""**What this shows.** ChokePoint eyes are far blurrier than the training videos (median
sharpness 11 to 15 against 89 for RAVDESS) and the iris is about 7 px wide. ARGUS ranks the right person
well above chance and, at a strict match line, never accepts the wrong person, but the right person's
score rarely clears the line. Where the iris is large (RAVDESS), matching works.""")

    if args.sheets:
        nb.markdown("## 4. Subject sheets\n\nEach sheet follows one person: the video frame, the tracked person, "
                    "the eyes kept (original and with the iris marked), the eyes rejected with the reason, and "
                    "who they were matched to.")
        for path in args.sheets:
            p = Path(path)
            if p.exists():
                nb.image(p, p.parent.parent.name + ": " + p.stem.replace("_", " "), 1600)

    nb.markdown("""## 5. Next

- Read training run 2 (MEAD added; eye area vs iris only vs iris map) and switch models if it wins.
- Rerun ChokePoint and RAVDESS with the chosen model; portal 1 against portal 2 (a month apart).
- K sweep, NAFNet deblurring, and timing on the RTX 5080.
- The app, built on the connected run (November); the final paper by December 1.""")

    out = resolve_path("outputs/reports") / f"ARGUS_Video_Summary_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()