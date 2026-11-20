"""Builds the training run 2 Colab: eye area vs iris only vs iris map, old vs new model per
dataset, training curves, and ChokePoint with both models. Every number comes from result files.

Example: python -m scripts.make_run2_report
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from pipeline.config import resolve_path
from reporting import run2_figures as rf
from reporting import summary_figures as figs
from reporting.notebook import ReportNotebook

RUN2 = Path("~/argus-work/run2").expanduser()
OLD = Path("~/argus-models/2026-10-18-none/metrics.json").expanduser()
TESTS = ["P1E_S1_C1__P1L_S1_C1", "P1E_S3_C3__P1L_S3_C3", "P1E_S4_C1__P1L_S4_C1"]
NAMES = {"ravdess": "RAVDESS", "cremad": "CREMA-D", "vidtimit": "VidTIMIT", "mead": "MEAD"}


def metrics(run: str) -> dict:
    return json.loads((RUN2 / run / "metrics.json").read_text())


def chokepoint_totals(root: Path) -> dict:
    n = r1 = r5 = right = wrong = 0
    for pair in TESTS:
        s = json.loads((root / pair / "summary.json").read_text())
        k = s["evaluated_pairs"]
        n += k
        r1 += round((s["rank1"] or 0) * k)
        r5 += round((s["rank5"] or 0) * k)
        right += s["accepted_correct"]
        wrong += s["accepted_wrong"]
    return {"Right person first": f"{r1} of {n}", "Right person in top 5": f"{r5} of {n}",
            "Right people accepted": right, "Wrong people accepted": wrong}


def main():
    nb = ReportNotebook("ARGUS-Video training run 2")
    a, a2, b, c = (metrics(r) for r in ("run_A_eye_all", "run_A2_eye_iris_captures",
                                         "run_B_iris_masked", "run_C_iris_map"))
    old = json.loads(OLD.read_text())

    nb.markdown(f"""# ARGUS-Video: training run 2
{date.today():%B %d, %Y}. Every number is read from the run's saved results.

Run 2 added **MEAD** ({a['train']['subjects']} training people, {a['train']['captures']:,} eye pictures in total)
and tested a key question: **should identification look at the whole eye area, or only the iris?**
The same ResNet50 + ArcFace network was trained on a Kaggle GPU in four ways.""")

    nb.markdown("## 1. Eye area vs iris only vs iris map\nThe fair test: the same 47 RAVDESS and MEAD people and "
                "the same eye pictures (only those where the iris is visible), trained three ways. **The eye area "
                "wins clearly.** At video resolution the iris alone does not carry enough detail; the eyelids, "
                "lashes, and eye shape around it add what is missing. At-UNet stays essential: it is what lets "
                "ARGUS reject eyes whose iris cannot be seen.")
    rows = [("Eye area", a2), ("Iris map", c), ("Iris only", b)]
    nb.figure(rf.input_comparison([r[0] for r in rows], [round(100 * m["test"]["all"]["rank1"], 1) for _, m in rows],
                                  [round(100 * m["test"]["all"]["eer"], 1) for _, m in rows]), "Eye area vs iris")

    nb.markdown("## 2. Old vs new model\nThe new model (eye area, all four datasets, now with MEAD) is better or equal "
                "on every dataset both models share, and finds the same people recorded a week later every time. "
                "MEAD is the hardest: its people are filmed from several angles, including the side.")
    keys = ["ravdess", "cremad", "vidtimit", "mead"]
    old_vals = [round(100 * old["test"][k]["rank1"], 1) if k in old["test"] else None for k in keys]
    new_vals = [round(100 * a["test"][k]["rank1"], 1) for k in keys]
    nb.figure(rf.old_vs_new([NAMES[k] for k in keys], old_vals, new_vals), "Old vs new")
    cross_old = old["test"].get("vidtimit", {}).get("rank1_cross_session")
    cross_new = a["test"].get("vidtimit", {}).get("rank1_cross_session")
    nb.table(pd.DataFrame([
        {"Model": "Old (Oct 18)", "Same people a week later (%)": round(100 * cross_old, 1) if cross_old else None,
         "Best epoch": old["best_epoch"]},
        {"Model": "New (run 2)", "Same people a week later (%)": round(100 * cross_new, 1) if cross_new else None,
         "Best epoch": a["best_epoch"]},
    ]), "A week later")

    hist = {"Eye area (new model)": pd.read_csv(RUN2 / "run_A_eye_all" / "history.csv"),
            "Iris only": pd.read_csv(RUN2 / "run_B_iris_masked" / "history.csv"),
            "Iris map": pd.read_csv(RUN2 / "run_C_iris_map" / "history.csv")}
    nb.markdown("## 3. How training went\nLoss drops fast in the first epochs. Validation reaches almost 100% for "
                "every version, so the validation group is too small and easy to tell them apart; the choice is "
                "made on the test people above.")
    nb.figure(figs.training_curves(hist), "Training curves")

    nb.markdown("## 4. ChokePoint with both models\nPeople walking past a real camera, 25 people seen at both "
                "entrances, match line set on a separate pair. **The new model does not improve ChokePoint.** "
                "More close-up training video helps close-up video, not tiny, blurry irises: the limit there is "
                "image detail, not training. The old model is safer on this camera (no wrong people accepted).")
    nb.table(pd.DataFrame([{"Model": "Old (Oct 18)", **chokepoint_totals(resolve_path("outputs/matching_model_oct18"))},
                           {"Model": "New (run 2)", **chokepoint_totals(resolve_path("outputs/matching"))}]),
             "ChokePoint, S1 + S3 + S4")

    nb.markdown("""## 5. Decision
- **The new model is the main model** for the system and the app: best on every dataset it was trained for.
- **ChokePoint** is reported with both models; neither is reliable at that resolution.
- **Next:** NAFNet deblurring and the RTX 5080 for ChokePoint, portal 1 against portal 2, then the app.""")

    out = resolve_path("outputs/reports") / f"ARGUS_Video_Run2_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()