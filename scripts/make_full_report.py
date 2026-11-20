"""Builds the full project Colab: every phase of ARGUS-Video on every dataset, from saved results.

Each section is one text block (heading, short summary, key table) plus at most two figures, so the
notebook reads top to bottom. Order follows the pipeline. A section whose result files are missing
is skipped with a note, so one missing file never stops the build.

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
from reporting.deblur_section import deblur_section, html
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


def pct(v) -> float | None:
    return None if v is None or pd.isna(v) else round(100 * float(v), 2)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def overview(nb, sec, ctx):
    rows = []
    track = ctx["track"]
    if not track.empty:
        rows.append(("People tracked (ChokePoint)",
                     f"{int(track['People found'].sum())} of {int(track['People with a visible face'].sum())} found, "
                     f"{int(track['ID switches'].sum())} ID switches"))
    m = load_json(ctx["exp"] / "matching" / "results.json")
    if m:
        a = m["scopes"]["all"]
        rows.append(("Identification, people never seen in training", f"Rank-1 {pct(a['rank1']):.1f}%, EER {pct(a['eer']):.2f}%"))
    ks = read_csv(ctx["exp"] / "ksweep" / "ksweep.csv")
    if not ks.empty:
        k5 = ks[(ks["k"] == 5) & (ks["scope"] == "all")].iloc[0]
        rows.append(("Pictures per eye (K sweep)", f"K = 5 chosen, {k5['ready_median_s']:.1f} s of video needed"))
    t = read_csv(ctx["exp"] / "portals" / "totals.csv")
    if not t.empty:
        c = t[t["kind"] == "cross_portal"].iloc[0]
        rows.append(("Same people at another entrance, a month later", f"Rank-1 {pct(c['rank1_pooled']):.1f}%"))
    rows.append(("Deblurring blurry eye pictures", "4 tools tried; none recovers iris detail (see section 6)"))
    speed = load_json(ctx["exp"] / "speed" / "results.json")
    if speed:
        rows.append(("Time per video (server CPU, no GPU)", f"{speed['summary']['total_s_median']:.2f} s median"))
    nb.markdown(f"""{sec('At a glance')}

{html(pd.DataFrame(rows, columns=['Measure', 'Result']))}

**How it works:** track the person (YOLOX), find the eyes (face mesh), keep the best K = 5 pictures per
eye, find the iris (At-UNet), turn each eye into a fingerprint (ResNet50 + ArcFace), and match it
against everyone in the gallery, at the same place or another one.""")


def datasets(nb, sec, ctx):
    stats = dataset_stats(ctx["captures"], ctx["cp_root"])
    nb.markdown(f"""{sec('Datasets')}
Results depend mostly on **how big and sharp the iris is**. RAVDESS and MEAD have large, sharp irises;
ChokePoint is the real-world case (people walking through doorways) with tiny, blurry irises, and is
used for testing only.

{html(stats)}""")
    nb.figure(figs.dataset_charts(stats), "Iris size and sharpness per dataset")


def tracking(nb, sec, ctx):
    track = ctx["track"]
    if track.empty:
        raise FileNotFoundError("no tracking scores")
    found, faces = int(track["People found"].sum()), int(track["People with a visible face"].sum())
    groups = track.assign(Group=track["Sequence"].str[:3].map(
        {"P1E": "Portal 1, entering", "P1L": "Portal 1, leaving", "P2E": "Portal 2, entering", "P2L": "Portal 2, leaving"}))
    cov = groups.groupby("Group")["Face frames with a track (%)"].mean().round(1)
    nb.markdown(f"""{sec('Tracking people (YOLOX)')}
**{found} of {faces}** people with a visible face were found over {len(track)} ChokePoint sequences,
with **{int(track['ID switches'].sum())}** ID switches, scored against ChokePoint's ground truth.""")
    nb.figure(figs.tracking_bars(cov.index.tolist(), cov.tolist(), f"{len(track)} sequences"), "Share of face frames with a track")
    add_video(nb, ctx["track_root"] / ctx["seq"] / "tracking.mp4", f"Tracking on {ctx['seq']} (press play)")


def capture_and_iris(nb, sec, ctx):
    caps = chokepoint.capture_table(ctx["cp_root"])
    with_caps = int(caps["Real people with captures"].sum()) if not caps.empty else 0
    tracked = int(caps["Real people tracked"].sum()) if not caps.empty else 0
    iris = chokepoint.iris_input_table(ctx["captures"], ["ravdess", "mead"])
    found = "" if iris.empty else ", ".join(
        f"{d.upper()} {100 - float(v):.0f}%" for d, v in zip(iris["Dataset"], iris["No iris found (%)"]))
    nb.markdown(f"""{sec('Eye pictures and iris segmentation (At-UNet)')}
Each eye picture is graded for sharpness, openness, and iris size, and only clear ones are kept:
**{with_caps} of {tracked}** tracked ChokePoint people got eye pictures. At-UNet then finds the iris;
an eye is kept only when its iris is found, centered, and round. Iris found: {found or '-'}.""")
    with tempfile.TemporaryDirectory() as tmp:
        nb.image(figs.segmentation_grid(sample_eyes(IrisSegmenter.from_config(), ctx["captures"]),
                                        Path(tmp) / "seg.png"), "Each eye: original, then the iris found by At-UNet (green)", 1400)


def identification(nb, sec, ctx):
    run2 = Path(RUN2).expanduser()
    train = training(Path("~/argus-models").expanduser(), run2 if run2.exists() else None)
    final = load_json(Path(FINAL_MODEL).expanduser() / "metrics.json")
    if final:
        train = pd.concat([train, pd.DataFrame([{
            "Model": "Final model (run 2, used by the app)", "Rank-1": round(100 * final["test"]["all"]["rank1"], 1),
            "EER": round(100 * final["test"]["all"]["eer"], 1), "Trained": True, "Epoch": final.get("best_epoch"),
            "Train people": final.get("train", {}).get("subjects"), "Train pictures": final.get("train", {}).get("captures")}])],
            ignore_index=True)
    table, unreliable, _, roc, _ = progress.matching_tables(ctx["exp"])
    keep = [c for c in table.columns if c in ("Scope", "People", "Rank-1 (%)", "EER (%)") or c.startswith("TAR at FAR 0.1%")]
    note = f" Too few wrong-person pairs to trust: {', '.join(unreliable)}." if unreliable else ""
    nb.markdown(f"""{sec('Identification (ResNet50 + ArcFace)')}
Each eye picture becomes a fingerprint; the same person's fingerprints land close together. The final
model was trained on RAVDESS, MEAD, CREMA-D, and VidTIMIT. All results are on people it never saw.

**Models trained (Rank-1 and EER in %):**
{html(train[['Model', 'Rank-1', 'EER', 'Epoch', 'Train people']]) if not train.empty else '-'}

**Final model per dataset:**{note}
{html(table[keep])}""")
    if not roc.empty:
        nb.figure(ef.roc_det(roc), "ROC and DET curves")
    motion = progress.motion_table(ctx["exp"])
    if not motion.empty:
        nb.figure(ef.motion_lines(motion), "Rank-1 as motion blur grows")


def ksweep(nb, sec, ctx):
    df = read_csv(ctx["exp"] / "ksweep" / "ksweep.csv")
    if df.empty:
        raise FileNotFoundError("no K sweep results")
    tar = next(c for c in df.columns if c.startswith("TAR@"))
    a = df[df["scope"] == "all"].set_index("k")
    shown = df[(df["scope"] == "all") & df["k"].isin(K_SHOWN)]
    view = pd.DataFrame({"K": shown["k"], "Rank-1 (%)": shown["rank1"].map(pct), "EER (%)": shown["eer"].map(pct),
                         f"TAR at FAR {tar[4:]} (%)": shown[tar].map(pct),
                         "Videos that reached K (%)": shown["complete"].map(pct),
                         "Median wait (s)": shown["ready_median_s"].round(2)})
    nb.markdown(f"""{sec('How many pictures per eye (K = 1, 2, 3, 5, 10)')}
Rank-1 stays near {pct(a.loc[1, 'rank1']):.0f}% from K = 1, so one picture already finds the right person.
More pictures make the yes/no decision safer (EER {pct(a.loc[1, 'eer']):.2f}% to {pct(a.loc[5, 'eer']):.2f}%,
TAR {pct(a.loc[1, tar]):.1f}% to {pct(a.loc[5, tar]):.1f}% from K = 1 to 5) for
{a.loc[5, 'ready_median_s'] - a.loc[1, 'ready_median_s']:.1f} s more video. Past K = 5 nothing improves,
and most videos never reach 10 clear pictures. **The app uses K = 5.**

{html(view)}""")
    nb.figure(ff.ksweep_lines(df), "K sweep, all test datasets")


def portals(nb, sec, ctx):
    off, on = read_csv(ctx["exp"] / "portals" / "totals.csv"), read_csv(ctx["exp"] / "portals_nafnet" / "totals.csv")
    if off.empty:
        raise FileNotFoundError("no portal results")
    rows = []
    for label, t in (("Off", off), ("On (GoPro NAFNet)", on)):
        for _, r in t.iterrows():
            rows.append({"Deblur": label, "Pairs": r["kind"].replace("_", " "), "People": int(r["evaluated_pairs"]),
                         "Rank-1 (%)": pct(r["rank1_pooled"]), "Accepted, right": int(r["accepted_correct"]),
                         "Accepted, wrong": int(r["accepted_wrong"])})
    nb.markdown(f"""{sec('Matching across locations (ChokePoint portal 1 vs portal 2)')}
The same people at two building entrances, a month apart. With eyes this small, matching across
locations stays hard, and deblurring does not change it.

{html(pd.DataFrame(rows))}""")


def improvements(nb, sec, ctx):
    before = load_json(resolve_path("outputs/before_iris_check") / TESTS[0] / "summary.json")
    after = load_json(ctx["matching"] / TESTS[0] / "summary.json")
    b_sum = run_file("b10_leave", "summary.json")
    if not (before and after and b_sum):
        raise FileNotFoundError("earlier run files")
    best = best_per_probe(pd.read_csv(ctx["matching"] / TESTS[0] / "scores.csv"))
    wrong_after = int(((best["score"] >= before["threshold"]) & ~best["genuine"]).sum())
    nb.markdown(f"""{sec('Getting better over time')}
The iris check and the sharpness floor (Nov 5) cut wrong people accepted and raised the right-person
rate on the same ChokePoint people. The video shows the connected run: green boxes have a scannable
eye; red text shows why an eye was rejected.""")
    nb.figure(figs.stage_lines([
        ("Wrong people accepted", "lower is better", ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [before["accepted_wrong"], wrong_after, b_sum["matched"] - b_sum["matched_correct"]], "{:.0f}"),
        ("Right person ranked first (%)", "higher is better", ["Oct 30\nfirst matching", "Nov 5\niris check", "Nov 5\nsharpness floor"],
         [100 * before["rank1_raw"], 100 * after["rank1"], rank1_run(run_file("b10_entry", "people.csv"),
                                                                     run_file("b10_leave", "people.csv"))], "{:.0f}%"),
    ]), "Getting better")
    add_video(nb, resolve_path("outputs/runs/b10_entry/video.mp4"), "The connected run (press play)")


def speed(nb, sec, ctx):
    _, stages, summary = progress.speed_tables(ctx["exp"])
    nb.markdown(f"""{sec('Speed')}
Measured on the server's 4 CPU cores with no GPU. Timing on the RTX 5080 comes with the app.

{html(summary)}""")
    nb.figure(ef.speed_bars(stages), "Time per stage")


def status(nb, sec, ctx):
    done = pd.DataFrame([
        ("Tracking, eye capture, iris check, connected run", "Done"),
        ("Final model (run 2, with MEAD); experiments A to E rerun with it", "Done, Nov 17"),
        ("Pictures per eye: K = 1, 2, 3, 5, 10", "Done, Nov 19"),
        ("Portal 1 vs portal 2 matching (ChokePoint)", "Done, Nov 19"),
        ("Deblurring: GoPro NAFNet, fine-tuned restorer, SCUNet, multi-frame fusion", "Done, Nov 19 (none recovers iris detail)"),
        ("App design (mockups)", "Done, Nov 19")], columns=["Item", "Status"])
    left = pd.DataFrame([
        ("The app and the end-to-end demo (phone video in, match out)", "Started"),
        ("Better capture: keep the best eye pictures from the whole walk", "Next"),
        ("Match line for the phone camera; runtime on the RTX 5080", "With the app"),
        ("Final report, tables, and clean code", "By Dec 1")], columns=["Item", "Status"])
    nb.markdown(f"""{sec('Done and what is left')}

{html(done)}

{html(left)}""")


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
**Full report, {date.today():%B %d, %Y}.** Every phase on every dataset, in pipeline order. Every number,
chart, picture, and video is read from saved results. Nothing needs to run; just scroll.""")

        sec = Sections()
        for build in (overview, datasets, tracking, capture_and_iris, deblur_section, identification,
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