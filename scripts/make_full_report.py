"""Builds the full project Colab: every phase of ARGUS-Video on every dataset, from saved results.

Order follows the pipeline: track, find eyes, capture, deblur blurry eye pictures (GoPro NAFNet
before the ResNet scan), segment the iris, identify, match across locations. Also covers the K
sweep, speed, and remaining work. A section whose result files are missing is skipped with a note,
so one missing file never stops the build.

Example: python -m scripts.make_full_report
"""

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from reporting import chokepoint, progress
from reporting import exp_figures as ef
from reporting import final_figures as ff
from reporting import summary_figures as figs
from reporting.deblur_section import deblur_section
from reporting.notebook import ReportNotebook
from scripts.make_summary import (TESTS, add_video, best_per_probe, dataset_stats, load_json, rank1_run,
                                  run_file, sample_eyes, training)

FINAL_MODEL = "~/argus-models/2026-11-05-eye-all"
RUN2 = "~/argus-work/run2"
K_SHOWN = [1, 2, 3, 5, 10]


class Sections:
    def __init__(self):
        self.n = 0

    def __call__(self, title: str) -> str:
        self.n += 1
        return f"## {self.n}. {title}"


def in_short(text: str) -> str:
    return f"> **In short:** {text}"


def pct(v) -> float | None:
    return None if v is None or pd.isna(v) else round(100 * float(v), 2)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def overview(nb, sec, ctx):
    rows = []
    track = ctx["track"]
    if not track.empty:
        rows.append(("People tracked (ChokePoint, ground truth)",
                     f"{int(track['People found'].sum())} of {int(track['People with a visible face'].sum())}, "
                     f"{int(track['ID switches'].sum())} ID switches"))
    m = load_json(ctx["exp"] / "matching" / "results.json")
    if m:
        a = m["scopes"]["all"]
        rows.append(("Identification, final model (all test datasets)",
                     f"Rank-1 {pct(a['rank1']):.2f}%, EER {pct(a['eer']):.2f}%"))
    ks = read_csv(ctx["exp"] / "ksweep" / "ksweep.csv")
    if not ks.empty:
        k5 = ks[(ks["k"] == 5) & (ks["scope"] == "all")].iloc[0]
        tar = next(c for c in ks.columns if c.startswith("TAR@"))
        rows.append(("K sweep: chosen K = 5 pictures per eye",
                     f"Rank-1 {pct(k5['rank1']):.1f}%, TAR at FAR {tar[4:]} {pct(k5[tar]):.1f}%, "
                     f"{k5['ready_median_s']:.1f} s median wait"))
    for name, label in (("portals", "GoPro off"), ("portals_nafnet", "GoPro on")):
        t = read_csv(ctx["exp"] / name / "totals.csv")
        if not t.empty:
            c = t[t["kind"] == "cross_portal"].iloc[0]
            rows.append((f"Portal 1 to portal 2, ChokePoint ({label})",
                         f"Rank-1 {pct(c['rank1_pooled']):.1f}%, accepted {int(c['accepted'])} "
                         f"({int(c['accepted_correct'])} right, {int(c['accepted_wrong'])} wrong)"))
    speed = load_json(ctx["exp"] / "speed" / "results.json")
    if speed:
        rows.append(("Processing time per video (server CPU, no GPU)",
                     f"{speed['summary']['total_s_median']:.2f} s median"))
    nb.markdown(sec("At a glance"))
    nb.table(pd.DataFrame(rows, columns=["Measure", "Result"]), "Key numbers")


def flow(nb, sec, ctx):
    nb.markdown(sec("How ARGUS-Video works") + """
1. **Track:** YOLOX finds every person in each frame; the tracker keeps one ID per person as they move.
2. **Find eyes:** the face mesh finds both eyes inside each tracked person.
3. **Capture:** each eye picture is graded for sharpness, openness, and iris size; ARGUS keeps K = 5 per eye.
4. **Deblur:** blurry eye pictures go through GoPro NAFNet; sharp ones skip it.
5. **Segment:** At-UNet finds the iris; an eye is kept only when its iris is found, centered, and round.
6. **Identify:** ResNet50 + ArcFace turns each eye picture into a fingerprint and compares it with the gallery.
7. **Match:** the same person found again at another location (another video, camera, or day).
""")


def datasets(nb, sec, ctx):
    stats = dataset_stats(ctx["captures"], ctx["cp_root"])
    nb.markdown(sec("Datasets") + "\n" + in_short(
        "results depend mostly on how big and sharp the iris is. RAVDESS and MEAD have large, sharp irises; "
        "ChokePoint is the real-world case, with tiny, blurry irises, and is used for testing only."))
    nb.table(stats, "Datasets: people, eye pictures, iris size, sharpness")
    nb.figure(figs.dataset_charts(stats), "Iris size and sharpness per dataset")


def tracking(nb, sec, ctx):
    track = ctx["track"]
    if track.empty:
        raise FileNotFoundError("no tracking scores")
    found, faces = int(track["People found"].sum()), int(track["People with a visible face"].sum())
    nb.markdown(sec("Phase 1: tracking people (YOLOX)") + "\n" + in_short(
        f"{found} of {faces} people with a visible face were found over {len(track)} ChokePoint sequences, "
        f"with {int(track['ID switches'].sum())} ID switches."))
    groups = track.assign(Group=track["Sequence"].str[:3].map(
        {"P1E": "Portal 1, entering", "P1L": "Portal 1, leaving", "P2E": "Portal 2, entering",
         "P2L": "Portal 2, leaving"}))
    cov = groups.groupby("Group")["Face frames with a track (%)"].mean().round(1)
    nb.figure(figs.tracking_bars(cov.index.tolist(), cov.tolist(),
                                 f"{len(track)} sequences: {found} of {faces} people found"), "Tracking coverage")
    nb.table(track, "Tracking scored against ChokePoint ground truth")
    add_video(nb, ctx["track_root"] / ctx["seq"] / "tracking.mp4", f"Person tracking on {ctx['seq']} (press play)")


def capture(nb, sec, ctx):
    caps = chokepoint.capture_table(ctx["cp_root"])
    if caps.empty:
        raise FileNotFoundError("no ChokePoint captures")
    nb.markdown(sec("Phase 2: finding eyes and taking eye pictures") + "\n" + in_short(
        f"{int(caps['Real people with captures'].sum())} of {int(caps['Real people tracked'].sum())} tracked "
        "people got eye pictures on ChokePoint. Each eye picture is graded; only clear ones are kept."))
    nb.table(caps, "Eye pictures per ChokePoint sequence")


def segmentation(nb, sec, ctx):
    nb.markdown(sec("Phase 3: iris segmentation (At-UNet)") + "\n" + in_short(
        "At-UNet, trained in the first ARGUS project, finds the iris inside each eye picture. "
        "ARGUS keeps an eye only when the iris is found, centered, and round."))
    with tempfile.TemporaryDirectory() as tmp:
        nb.image(figs.segmentation_grid(sample_eyes(IrisSegmenter.from_config(), ctx["captures"]),
                                        Path(tmp) / "seg.png"), "Iris found by At-UNet", 1500)
    iris = chokepoint.iris_input_table(ctx["captures"], ["ravdess", "mead"])
    if not iris.empty:
        nb.figure(figs.iris_found_bars(iris["Dataset"].str.upper().tolist(),
                                       (100 - iris["No iris found (%)"].astype(float)).round(1).tolist()),
                  "Share of eye pictures with the iris found")


def identification(nb, sec, ctx):
    nb.markdown(sec("Phase 4: identification (ResNet50 + ArcFace)") + "\n" + in_short(
        "each eye picture becomes a fingerprint; the same person's fingerprints land close together. "
        "The final model (run 2) was trained on RAVDESS, MEAD, CREMA-D, and VidTIMIT; tests use people "
        "it never saw."))
    run2 = Path(RUN2).expanduser()
    train = training(Path("~/argus-models").expanduser(), run2 if run2.exists() else None)
    final = load_json(Path(FINAL_MODEL).expanduser() / "metrics.json")
    if final:
        train = pd.concat([train, pd.DataFrame([{
            "Model": "Final model (run 2, used by the app)", "Rank-1": round(100 * final["test"]["all"]["rank1"], 1),
            "EER": round(100 * final["test"]["all"]["eer"], 1), "Trained": True, "Epoch": final.get("best_epoch"),
            "Train people": final.get("train", {}).get("subjects"),
            "Train pictures": final.get("train", {}).get("captures")}])], ignore_index=True)
    if not train.empty:
        nb.table(train, "Models trained (test set, people never seen in training)")
        nb.figure(figs.training_bars(train["Model"].tolist(), train["Rank-1"].tolist(), train["EER"].tolist(),
                                     train["Trained"].tolist()), "Control vs trained models")

    table, unreliable, _, roc, _ = progress.matching_tables(ctx["exp"])
    nb.markdown("**A. Verification:** how often the right person is accepted while wrong people are kept out. "
                "Rerun on Nov 17 with the final model.")
    nb.table(table, "Verification per dataset")
    if unreliable:
        nb.markdown("*Too few wrong-person pairs to trust: " + ", ".join(unreliable) + ".*")
    if not roc.empty:
        nb.figure(ef.roc_det(roc), "ROC and DET curves")

    topk = progress.topk_table(ctx["exp"])
    if not topk.empty:
        nb.markdown("**B. Single picture vs. Top-K.**")
        nb.table(topk, "Top-K")
        nb.figure(ef.topk_lines(topk), "Rank-1 and EER vs. K (Top-K experiment)")

    quality = progress.quality_tables(ctx["exp"])
    if "grade" in quality and "iris level" in quality:
        nb.markdown("**C. Accuracy per quality level.** Better eye pictures give better matches.")
        nb.figure(ef.quality_bars(quality["grade"], quality["iris level"]), "Rank-1 by grade and iris size")
        if "dataset" in quality:
            nb.table(quality["dataset"], "Accuracy per dataset (single picture)")

    motion = progress.motion_table(ctx["exp"])
    if not motion.empty:
        nb.markdown("**D. Motion levels.** How accuracy changes as eye pictures get more motion blur.")
        nb.table(motion, "Accuracy as motion blur grows")
        nb.figure(ef.motion_lines(motion), "Rank-1 as motion blur grows")


def ksweep(nb, sec, ctx):
    df = read_csv(ctx["exp"] / "ksweep" / "ksweep.csv")
    if df.empty:
        raise FileNotFoundError("no K sweep results")
    tar = next(c for c in df.columns if c.startswith("TAR@"))
    a = df[df["scope"] == "all"].set_index("k")
    nb.markdown(sec("K sweep: how many pictures per eye") + "\n" + in_short(
        f"Rank-1 stays near {pct(a.loc[1, 'rank1']):.0f}% from K = 1, so one picture already finds the right "
        f"person. More pictures make the yes/no decision safer: EER {pct(a.loc[1, 'eer']):.2f}% at K = 1 to "
        f"{pct(a.loc[5, 'eer']):.2f}% at K = 5, TAR at FAR {tar[4:]} {pct(a.loc[1, tar]):.1f}% to "
        f"{pct(a.loc[5, tar]):.1f}%, for {a.loc[5, 'ready_median_s'] - a.loc[1, 'ready_median_s']:.1f} s more "
        "video. Past K = 5 nothing improves, and most videos never reach 10 clear pictures. The app uses K = 5."))
    shown = df[(df["scope"] == "all") & df["k"].isin(K_SHOWN)].copy()
    view = pd.DataFrame({
        "K": shown["k"], "Pictures per eye, actual": shown["captures_per_eye"].round(2),
        "Videos that reached K (%)": shown["complete"].map(pct), "Rank-1 (%)": shown["rank1"].map(pct),
        "EER (%)": shown["eer"].map(pct), f"TAR at FAR {tar[4:]} (%)": shown[tar].map(pct),
        "Median wait (s)": shown["ready_median_s"].round(2)})
    nb.table(view, "K sweep, all test datasets (K = 1, 2, 3, 5, 10)")
    nb.figure(ff.ksweep_lines(df), "K sweep charts")
    per = df[df["k"].isin(K_SHOWN) & (df["scope"] != "all")]
    per = per.assign(**{"Rank-1 (%)": per["rank1"].map(pct), "EER (%)": per["eer"].map(pct)})
    nb.table(per[["k", "scope", "subjects", "Rank-1 (%)", "EER (%)", "ready_median_s"]].rename(columns={
        "k": "K", "scope": "Dataset", "subjects": "People", "ready_median_s": "Median wait (s)"}),
        "K sweep per dataset (per-dataset TAR left out: too few wrong-person pairs)")


def portals(nb, sec, ctx):
    off, on = read_csv(ctx["exp"] / "portals" / "totals.csv"), read_csv(ctx["exp"] / "portals_nafnet" / "totals.csv")
    if off.empty:
        raise FileNotFoundError("no portal results")
    nb.markdown(sec("Phase 6: matching across locations (ChokePoint portal 1 vs portal 2)") + "\n" + in_short(
        "the same people at two building entrances, a month apart. GoPro on vs off is shown side by side."))
    rows = []
    for label, t in (("GoPro off", off), ("GoPro on", on)):
        for _, r in t.iterrows():
            rows.append({"Deblur": label, "Pairs": r["kind"].replace("_", " "), "People evaluated": int(r["evaluated_pairs"]),
                         "Rank-1 (%)": pct(r["rank1_pooled"]), "Accepted": int(r["accepted"]),
                         "Accepted, right": int(r["accepted_correct"]), "Accepted, wrong": int(r["accepted_wrong"])})
    table = pd.DataFrame(rows)
    nb.table(table, "Portal matching, GoPro off vs on")
    kinds = sorted(table["Pairs"].unique())
    nb.figure(ff.grouped_bars(kinds, {d: [float(table[(table["Deblur"] == d) & (table["Pairs"] == k)]["Rank-1 (%)"].iloc[0])
                                          for k in kinds] for d in table["Deblur"].unique()},
                              "Rank-1 across locations, GoPro off vs on", "Rank-1 (%)"), "Portal Rank-1")
    detail = read_csv(ctx["exp"] / "portals" / "portals.csv")
    if not detail.empty:
        nb.table(detail, "Every location pair (GoPro off)")


def improvements(nb, sec, ctx):
    before = load_json(resolve_path("outputs/before_iris_check") / TESTS[0] / "summary.json")
    after = load_json(ctx["matching"] / TESTS[0] / "summary.json")
    b_sum = run_file("b10_leave", "summary.json")
    if not (before and after and b_sum):
        raise FileNotFoundError("earlier run files")
    best = best_per_probe(pd.read_csv(ctx["matching"] / TESTS[0] / "scores.csv"))
    wrong_after = int(((best["score"] >= before["threshold"]) & ~best["genuine"]).sum())
    nb.markdown(sec("Getting better over time (ChokePoint P1E_S1 to P1L_S1)"))
    nb.figure(figs.stage_lines([
        ("Wrong people accepted", "lower is better", ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [before["accepted_wrong"], wrong_after, b_sum["matched"] - b_sum["matched_correct"]], "{:.0f}"),
        ("Right person ranked first (%)", "higher is better", ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [100 * before["rank1_raw"], 100 * after["rank1"], rank1_run(run_file("b10_entry", "people.csv"),
                                                                     run_file("b10_leave", "people.csv"))], "{:.0f}%"),
    ]), "Getting better")
    nb.markdown("**Then (Oct 30):** the first demo kept blurry eyes and eyes with no visible iris.")
    add_video(nb, resolve_path("outputs/demo/chokepoint_P1E_S1_C1/what_argus_sees.mp4"), "Then: Oct 30 demo")
    nb.markdown("**Now:** the connected run. Green boxes have a scannable eye; red text shows why an eye was rejected.")
    add_video(nb, resolve_path("outputs/runs/b10_entry/video.mp4"), "Now: connected run")


def speed(nb, sec, ctx):
    _, stages, summary = progress.speed_tables(ctx["exp"])
    nb.markdown(sec("Speed") + "\n" + in_short(
        "measured on the server's 4 CPU cores with no GPU. GPU timing on the RTX 5080 is next."))
    nb.table(summary, "Time per video")
    nb.table(stages, "Time per stage")
    nb.figure(ef.speed_bars(stages), "Time per stage")


def status(nb, sec, ctx):
    done = [("Person tracking (YOLOX), scored against ChokePoint ground truth", "Done"),
            ("Eye capture per tracked person, iris check, sharpness floor", "Done"),
            ("Connected run: video to identity in one flow", "Done"),
            ("Final model (run 2, with MEAD)", "Done"),
            ("Proposal experiments A to E rerun with the final model", "Done, Nov 17"),
            ("K sweep, K = 1 to 10", "Done, Nov 19"),
            ("GoPro NAFNet deblurring tested on real blurry eye pictures", "Done, Nov 19"),
            ("Portal 1 vs portal 2, GoPro off and on", "Done, Nov 19"),
            ("App design (mockups)", "Done, Nov 19")]
    left = [("GoPro step wired into the pipeline for blurry pictures only, with a safety check", "Next"),
            ("Match line per camera", "Next"),
            ("ARGUS weights vs ImageNet start, CASIA baseline", "Next"),
            ("Speed on the RTX 5080 GPU", "Next"),
            ("Lock the final model; check every proposal item", "Next"),
            ("The app and the phone demo (record, upload, match)", "After the above"),
            ("Final paper (IEEE)", "By Dec 1")]
    nb.markdown(sec("Done and what is left"))
    nb.table(pd.DataFrame(done, columns=["Item", "Status"]), "Done")
    nb.table(pd.DataFrame(left, columns=["Item", "Status"]), "What is left")


def main():
    track_cfg = load_config("tracking")
    report_cfg = load_config("report")
    out_dir = resolve_path(report_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        ctx = {"exp": resolve_path("outputs/experiments"), "captures": resolve_path("outputs/datasets/captures"),
               "cp_root": resolve_path(track_cfg["capture"]["output_dir"]),
               "track_root": resolve_path(track_cfg["output_dir"]), "matching": resolve_path("outputs/matching"),
               "seq": report_cfg["chokepoint"]["sequence"], "tmp": Path(tmp)}
        ctx["track"] = chokepoint.tracking_scores(ctx["track_root"])

        nb = ReportNotebook(f"ARGUS-Video Full Report ({date.today():%B %d, %Y})")
        nb.markdown(f"""# ARGUS-Video: Motion-Aware Biometric Identification
**Full report, {date.today():%B %d, %Y}.** Every phase of the project on every dataset, in pipeline order.
Every number, chart, picture, and video is read from saved result files by `scripts/make_full_report.py`.
All cells already show their output; nothing needs to run.""")

        sec = Sections()
        for build in (overview, flow, datasets, tracking, capture, segmentation, deblur_section, identification,
                      ksweep, portals, improvements, speed, status):
            try:
                build(nb, sec, ctx)
                print(f"Built: {build.__name__}")
            except Exception as err:
                nb.markdown(f"*Section `{build.__name__}` skipped: {err}*")
                print(f"Skipped {build.__name__}: {type(err).__name__}: {err}")

        path = out_dir / f"ARGUS_Video_Full_Report_{date.today():%Y-%m-%d}.ipynb"
        nb.save(path)
        print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()