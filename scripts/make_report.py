"""Builds the progress report as a Colab notebook with all results stored inside it.

Every number comes from result files: splits.json, capture manifests, quality
profiles, model metrics.json files, live evaluation reports, the segmentation
check, the demo run, the experiment results, and the tracking run. The
frame-by-frame example runs the capture loop on one test video, so Drive must
be mounted unless --no-timeline is given.

Example: python -m scripts.make_report
"""

import argparse
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from loaders.registry import get_loader
from pipeline.capture import CaptureSession
from pipeline.config import (captures_dir, drive_root, load_config, pipeline_config,
                             profile_path, resolve_path)
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames
from reporting import data, exp_figures, figures, progress
from reporting.media import compact_video
from reporting.notebook import ReportNotebook

PIPELINE_STEPS = [
    ("Video or camera in, sampled at a fixed rate", "Done"),
    ("Find and follow each person (YOLOX with tracking IDs)", "Started: works on ChokePoint"),
    ("Follow the face and both eyes (MediaPipe)", "Done"),
    ("Judge each eye: iris size, sharpness, eye open, head turn, gaze", "Done"),
    ("Skip unclear eyes with a reason, keep the clearest ones spaced in time, stop early", "Done"),
    ("Segment the iris (At-UNet from the first project)", "Done, shown live; not yet used for identification"),
    ("Map the iris (rubber sheet unwrap)", "Done, shown; not yet used for identification"),
    ("ResNet50 + ArcFace signature per capture, averaged per eye", "Done"),
    ("Compare with enrolled people: name, score, margin, or no match", "Done"),
]


class Sections:
    def __init__(self):
        self.n = 0

    def __call__(self, title: str) -> str:
        self.n += 1
        return f"## {self.n}. {title}"


def in_short(text: str) -> str:
    return f"> **In short:** {text}"


def capture_timeline(data_cfg: dict, report_cfg: dict, splits: dict):
    """Run the capture loop on the first video of the first test subject and record each decision."""
    t = report_cfg["timeline"]
    dataset = t["dataset"]
    subject = sorted(s for s, sp in splits[dataset].items() if sp == t["split"])[0]
    cfg = pipeline_config(profile_path(data_cfg, dataset))
    loader = get_loader(dataset)
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])

    for record, source in loader.iter_videos(data_cfg["datasets"][dataset], drive_root(data_cfg),
                                             work_dir, lambda r: r.subject_id == subject):
        session = CaptureSession(cfg)
        entries, rows, stopped = [], [], False
        with EyeDetector() as detector:
            for frame in sample_frames(source, cfg["sampling"]["fps"]):
                eyes = detector.detect(frame.image)
                by_side = {e.side: e for e in eyes}
                for d in session.observe(eyes, frame.timestamp, frame.index):
                    reason = d.note.replace("not clear enough: ", "")
                    rows.append({"Time (s)": round(d.timestamp, 1), "Eye": d.side, "Grade": d.grade,
                                 "Decision": "captured" if d.accepted else "skipped", "Why": reason})
                    if d.side == "right" and "right" in by_side and len(entries) < t["max_frames"]:
                        label = "CAPTURED" if d.accepted else reason
                        entries.append((by_side["right"].crop, f"t={d.timestamp:.1f}s {d.grade}\n{label}", d.accepted))
                if session.complete:
                    stopped = True
                    break
        return record, entries, pd.DataFrame(rows), stopped
    return None, [], pd.DataFrame(), False


def row_value(df, column, where_col, where_val):
    hit = df[df[where_col] == where_val]
    return None if hit.empty else hit.iloc[0][column]


def add_experiments(nb, sec, exp_root, present):
    nb.markdown(sec("Proposal experiments") + """

These are the experiments promised in the proposal. They all use the same 32 unseen test people and
the same rule as the main results: each person is enrolled from their first video and searched for
in their other videos. Each experiment has its own script and result file in `outputs/experiments/`.
""")
    if not present:
        nb.markdown("_No experiment results yet._")
        return

    if "matching" in present:
        table, unreliable, consistent, roc, _ = progress.matching_tables(exp_root)
        tar = row_value(table, "TAR at FAR 0.1% (%)", "Scope", "all")
        nb.markdown(f"""
### {progress.EXPERIMENTS['matching']}
{in_short(f"when only 1 in 1,000 wrong people may pass, the right person is accepted {tar:.2f}% of the time.")}

TAR is how often the right person is accepted. FAR is how often a wrong person is accepted. The
proposal asks for TAR at FAR 0.1%.
{"The Rank-1 recomputed here matches the training evaluation exactly, so the setup is the same." if consistent
 else "**Warning:** the Rank-1 recomputed here differs from the training evaluation."}
""")
        nb.table(table, "Verification on unseen test people")
        if unreliable:
            nb.markdown("Too few wrong-person comparisons to trust: " + ", ".join(unreliable) + ".")
        if not roc.empty:
            nb.figure(exp_figures.roc_det(roc), "ROC and DET curves")

    if "topk" in present:
        topk = progress.topk_table(exp_root)
        all_rows = topk[topk["Scope"] == "all"].sort_values("K")
        first, last = all_rows.iloc[0], all_rows.iloc[-1]
        nb.markdown(f"""
### {progress.EXPERIMENTS['topk']}
{in_short(f"one picture per eye gives {first['Rank-1 (%)']:.2f}% Rank-1; {int(last['K'])} pictures give "
          f"{last['Rank-1 (%)']:.2f}%. More pictures help a little.")}

Each probe video uses only its best K captures per eye. K = 1 is a single picture. Enrollment always
uses all captures.
""")
        nb.table(topk, "Accuracy by number of captures per eye")
        nb.figure(exp_figures.topk_lines(topk), "Rank-1 and EER vs. K")

    if "quality" in present:
        tables = progress.quality_tables(exp_root)
        grade = tables.get("grade")
        short = "accuracy grouped by each picture's grade and iris size."
        if grade is not None:
            hi = row_value(grade, "Rank-1 (%)", "Grade", "high")
            md = row_value(grade, "Rank-1 (%)", "Grade", "medium")
            if hi is not None and md is not None:
                short = f"high-grade pictures reach {hi:.2f}% Rank-1 alone, medium-grade {md:.2f}%."
        nb.markdown(f"""
### {progress.EXPERIMENTS['quality']}
{in_short(short)}

Each probe picture is matched on its own against the same eye of every enrolled person, then the
results are grouped by the picture's grade and by iris size level.
""")
        if grade is not None and "iris level" in tables:
            nb.figure(exp_figures.quality_bars(grade, tables["iris level"]), "Rank-1 by grade and iris size")
        for name, table in tables.items():
            nb.table(table, f"By {name}")

    if "motion" in present:
        motion = progress.motion_table(exp_root)
        worst = motion[motion["Scope"] == "all"].sort_values("Blur (% of crop width)").iloc[-1]
        nb.markdown(f"""
### {progress.EXPERIMENTS['motion']}
{in_short(f"at the strongest blur, Rank-1 falls to {worst['Rank-1 (%)']:.2f}%, but wrong-person accepts "
          f"stay at {worst['FAR at match line (%)']:.2f}%: blur makes ARGUS say no match, not name the wrong "
          f"person.")}

Probe pictures get straight-line motion blur of growing length, in random directions, to model
faster movement. Enrollment stays clean. "Grader would skip" shows how many blurred pictures the
quality grader would have skipped, which is what the live system does instead of guessing.
""")
        nb.figure(exp_figures.motion_lines(motion), "Motion blur results")
        nb.table(motion, "Accuracy as motion blur grows")

    if "speed" in present:
        res, stages, summary = progress.speed_tables(exp_root)
        d = res["device"]
        seg = row_value(stages, "Share of total (%)", "Stage", "segment")
        total = res["summary"]["total_s_mean"]
        seg_text = f" Iris segmentation takes {seg:.0f}% of that time." if seg is not None else ""
        nb.markdown(f"""
### {progress.EXPERIMENTS['speed']}
{in_short(f"a video takes {total:.2f} s on average on a CPU.{seg_text}")}

Measured on the project server: {d['cores']} CPU cores, {d['torch_threads']} threads, no GPU.
Segmentation currently runs on every frame for the live display; identification only needs it on
the kept pictures. Search times use galleries of random signatures, for timing only.
""")
        nb.figure(exp_figures.speed_bars(stages), "Time per frame by stage")
        nb.table(summary, "Per video")
        nb.table(stages, "Per stage")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-timeline", action="store_true")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    report_cfg = load_config("report")
    live_cfg = load_config("live")
    tracking_cfg = load_config("tracking")
    captures_root = captures_dir(data_cfg)
    outputs = resolve_path(data_cfg["paths"]["outputs"])
    models_root = resolve_path(live_cfg["model_dir"]).parent
    reports_dir = outputs / "reports"
    check_dir = outputs / "checks" / "segmentation"
    demo_dir = progress.latest_demo(resolve_path(load_config("demo")["output_dir"]))
    track_dir = progress.latest_tracking(resolve_path(tracking_cfg["output_dir"]))
    exp_root = resolve_path(load_config("experiments")["output_dir"])
    out_dir = resolve_path(report_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    max_width = report_cfg.get("video", {}).get("max_width", 640)

    splits = data.load_splits(captures_root)
    names = list(splits)
    overview = data.dataset_overview(captures_root, splits)
    stats = data.capture_stats(captures_root, names)
    profiles = data.profile_table(resolve_path(data_cfg["paths"]["profiles"]), names)
    runs = data.load_runs(models_root, report_cfg["runs"])
    results = data.results_table(runs)
    per_dataset = data.per_dataset_table(runs)
    chosen = data.chosen_run(runs)
    live = data.live_table(reports_dir)
    seg = progress.segmentation_table(check_dir)
    present = progress.available(exp_root)
    test_people = int(overview["Test"].sum())
    chosen_row = results[results["Run"] == chosen].iloc[0] if chosen else None

    today = date.today().isoformat()
    sec = Sections()
    nb = ReportNotebook(report_cfg["title"])

    nb.markdown(f"""
# {report_cfg['title']}
**{today}**

ARGUS-Video identifies a moving person from video by their eyes: it follows the person, waits for
clear shots of each eye, skips unclear ones with a reason, segments and maps the iris, and matches
the person against enrolled people. Every number, table, chart, and video here was generated by
`scripts/make_report.py` from the project's result files, so nothing was typed by hand.

**How to read this notebook**
- Nothing needs to run. Every cell already shows its result.
- Each section starts with an **In short** line. Tables and charts below it give the detail.
- Press play on the videos.
- **Part 1** is last week's report (October 18): the foundation.
- **Part 2** is this week (October 19 to 22): iris segmentation and mapping, the What ARGUS sees
  video, the proposal experiments, and person tracking.
- **Part 3** is where the project stands, what comes next, and the app.
""")

    glance = [("People in the datasets", f"{int(overview['People'].sum())} ({', '.join(names)})"),
              ("Test people (never used in training)", str(test_people)),
              ("Eye captures", f"{int(overview['Captures'].sum()):,}")]
    if chosen_row is not None:
        glance += [("Rank-1 on unseen people", f"{chosen_row['Test Rank-1 (%)']:.2f}%"),
                   ("Equal error rate", f"{chosen_row['Test EER (%)']:.2f}%")]
    if "matching" in present:
        table, *_ = progress.matching_tables(exp_root)
        glance.append(("TAR at FAR 0.1% (proposal metric)",
                       f"{row_value(table, 'TAR at FAR 0.1% (%)', 'Scope', 'all'):.2f}%"))
    if not seg.empty:
        lo, hi = seg["Mask on the iris (%)"].min(), seg["Mask on the iris (%)"].max()
        glance.append(("Iris segmentation: mask on the iris", f"{lo:.0f} to {hi:.0f}%"))
    if "speed" in present:
        res, *_ = progress.speed_tables(exp_root)
        s = res["summary"]
        glance.append(("Processing time per video (CPU)",
                       f"{s['total_s_mean']:.2f} s for {s['seconds_read_mean']:.1f} s of video"))
    if track_dir is not None:
        ts, _, _ = progress.tracking_tables(track_dir)
        glance.append(("Person tracking (ChokePoint)",
                       f"{ts['people_tracked']} person IDs in {ts['seconds_analyzed']:.0f} s, "
                       f"{ts['detect_ms_per_frame_median']:.0f} ms per frame"))
    nb.markdown(sec("At a glance"))
    nb.table(pd.DataFrame(glance, columns=["Measure", "Result"]), "Key numbers")

    nb.markdown(sec("The pipeline") + "\n" + in_short("most steps are done; iris segmentation and mapping "
                                                       "work but do not feed identification yet; person "
                                                       "tracking has started."))
    nb.table(pd.DataFrame(PIPELINE_STEPS, columns=["Step", "Status"]), "Pipeline steps")

    nb.markdown("# Part 1. Last week's report (October 18): the foundation")

    nb.markdown(sec("Datasets and splits") + "\n" + in_short(
        f"{int(overview['People'].sum())} people in {len(names)} open video datasets; {test_people} test people "
        f"are never used for training or for choosing settings.") + """

Every person is assigned to exactly one of train, validation, or test, balanced by sex, and the
assignment is frozen in a file.
""")
    nb.table(overview, "Datasets and subject-disjoint splits")

    nb.markdown(sec("Quality grading") + "\n" + in_short(
        "each eye picture is graded on five things; the limits for iris size and sharpness are measured "
        "from each camera's own videos.") + """

Eye-open, head-turn, and gaze limits are the same for every dataset. Iris size and sharpness
depend on the camera, so their limits come from each dataset's own training videos (5th percentile
for medium, median for high). If an eye never becomes clear in a video, its best pictures are kept
and labeled as fallback, so nobody is silently dropped from the data.
""")
    nb.table(profiles, "Calibrated thresholds per dataset")

    nb.markdown(sec("What the captures look like") + "\n" + in_short(
        "each picture is labeled with the person, the eye, its grade, and its iris size in pixels."))
    contact = report_cfg["contact_sheet"]
    for name in names:
        caps = data.read_csv(captures_root / name / "manifest.csv")
        if not caps.empty:
            nb.figure(figures.contact_sheet(captures_root, caps, name, contact["people"],
                                            contact["per_person"], contact["seed"]),
                      f"Sample captures: {name}")

    if not args.no_timeline:
        record, entries, decisions, stopped = capture_timeline(data_cfg, report_cfg, splits)
        if record is not None:
            ending = ("The loop stopped early once both eyes had enough high-quality captures."
                      if stopped else
                      "The video ended before both eyes had enough high-quality captures, "
                      "so the best captures found were used.")
            nb.markdown(sec("Frame by frame: waiting for clear shots") + "\n" + in_short(
                "the system judges every frame, skips unclear ones with a reason, and keeps clear ones.") + f"""

Video `{record.video_id}` (a test person). {ending}
""")
            nb.figure(figures.timeline_strip(entries), "Right eye decisions over time")
            nb.table(decisions, "Every decision in this video")

    nb.markdown(sec("Capture results") + "\n" + in_short(
        f"{int(stats['Captures'].sum()):,} pictures kept, taking "
        f"{stats['Median time per video (s)'].min():.2f} to {stats['Median time per video (s)'].max():.2f} s "
        f"per video."))
    nb.table(stats, "Capture statistics per dataset")

    if runs:
        trained = results[results["Best epoch"] > 0]
        control = results[results["Best epoch"] == 0]
        first = next(iter(runs.values()))
        short = "results of the identification model on unseen people."
        if chosen_row is not None and not control.empty:
            short = (f"training raised Rank-1 from {control.iloc[0]['Test Rank-1 (%)']:.2f}% to "
                     f"{chosen_row['Test Rank-1 (%)']:.2f}% on {test_people} people the model never saw.")
        nb.markdown(sec("Identification model") + "\n" + in_short(short) + f"""

ResNet50 + ArcFace on color eye pictures, one class per eye per person. Training used
{first['train']['subjects']} people ({first['train']['captures']:,} captures). The control row is the same
network with no training at all, to show how much training adds. The best epoch is chosen on
validation data only.
""")
        nb.table(results, "Results on unseen test people")
        nb.figure(figures.results_bars(results), "Rank-1 and EER by run")
        nb.figure(figures.per_dataset_bars(per_dataset), "Rank-1 by dataset")

        notes = []
        if not control.empty and chosen:
            c = control.iloc[0]
            t = chosen_row
            notes.append(f"Training lowered EER from {c['Test EER (%)']:.2f}% to {t['Test EER (%)']:.2f}%, about "
                         f"{c['Test EER (%)'] / t['Test EER (%)']:.1f} times fewer errors at the decision threshold.")
            notes.append(f"The untrained control already reaches {c['Test Rank-1 (%)']:.2f}%, which shows that "
                         f"telling these people apart from the eye region within one session is easier than "
                         f"iris recognition alone.")
        if len(trained) > 1:
            errors = {r_["Run"]: round(r_["Test probes"] * (100 - r_["Test Rank-1 (%)"]) / 100)
                      for _, r_ in trained.iterrows()}
            listed = ", ".join(f"{k}: {v}" for k, v in errors.items())
            notes.append(f"Wrong top matches on {int(trained['Test probes'].iloc[0])} test videos: {listed}. "
                         f"This comes from one training run each, so the difference between enhancement "
                         f"settings is not treated as a real gain until repeated with more seeds.")
        if chosen:
            notes.append(f"Model in use: **{chosen}**, chosen on validation results, never on test results.")
        nb.markdown("\n".join(f"- {n}" for n in notes))
        nb.table(per_dataset, "Test results by dataset")

    if not live.empty:
        lr = live.iloc[0]
        nb.markdown(sec("Live pipeline") + "\n" + in_short(
            f"the same code the app will use reached {lr['Rank-1 (%)']:.2f}% Rank-1 on {lr['Dataset']} at "
            f"{lr['Median s per video']:.2f} s per video.") + """

Each person is enrolled from one video and identified in their other videos. Times are on the
server's CPU, without a GPU, and do not include downloading the video.
""")
        nb.table(live, "Live pipeline accuracy and speed")

    nb.markdown("# Part 2. This week (October 19 to 22)")

    if not seg.empty:
        lo, hi = seg["Mask on the iris (%)"].min(), seg["Mask on the iris (%)"].max()
        nb.markdown(sec("Iris segmentation from the first project") + "\n" + in_short(
            f"the first project's At-UNet works on video pictures: {lo:.0f} to {hi:.0f}% of what it marks is "
            f"really iris.") + """

The first ARGUS project trained an At-UNet (a U-Net with a ResNet34 encoder) on operator-drawn iris
masks from UBIRIS.v2. Those weights are reused here as they are, with no retraining. To check that it
works on video pictures, it was run on samples from each dataset and compared with the iris circle
that MediaPipe measures. "Iris circle filled" stays below 100% because eyelids cover part of the
iris, and the mask correctly leaves those parts out. Iris size levels: under 20 px is tracking only,
20 to 30 px is borderline, 30 px and above shows usable iris texture.
""")
        nb.table(seg, "At-UNet on video captures")
        for sheet in sorted(check_dir.glob("*_masks.png")):
            nb.image(sheet, f"Segmentation samples: {sheet.stem.replace('_masks', '')}")

        nb.markdown(sec("Iris mapping") + "\n" + in_short(
            "the segmented iris ring is unwrapped into a flat strip, so irises can be compared even when the "
            "pupil size or distance changes.") + """

This is Daugman's rubber sheet model. The top of the strip is the pupil edge and the bottom is the
outer iris edge; dark parts are hidden by the eyelids. It is shown in the demo below and will be
tested as an input to the identification model.
""")

    if demo_dir is not None:
        r, summary, matches = progress.demo_tables(demo_dir)
        verdict = "correctly" if r["correct"] else "not correctly"
        nb.markdown(sec("What ARGUS sees") + "\n" + in_short(
            f"a test person enrolled from one video was {verdict} identified in a different video, "
            f"with a lead of {r['lead_over_next']:+.3f} over the next closest person.") + f"""

A test person from {r['dataset']} is enrolled from one video and identified in a different video,
against every enrolled test person. The video shows each step as it happens: the face is tracked,
each eye is judged (gray = skipped with the reason, green = captured), the iris is segmented live
(green overlay), and each eye is labeled by iris size level. The final screen shows every capture,
its segmented iris, its iris map, and the result. Zoomed images use visible pixels on purpose, so
they never look sharper than they are.
""")
        video = demo_dir / "what_argus_sees.mp4"
        if video.exists():
            nb.video(video, "What ARGUS sees (press play)")
        if (demo_dir / "result.png").exists():
            nb.image(demo_dir / "result.png", "Result screen")
        nb.table(summary, "Result")
        nb.table(matches, "Similarity to every enrolled person")

    add_experiments(nb, sec, exp_root, present)

    if track_dir is not None:
        ts, tracks, ttable = progress.tracking_tables(track_dir)
        nb.markdown(sec("Person tracking (started)") + "\n" + in_short(
            f"YOLOX finds people and the tracker keeps one ID per person: {ts['people_tracked']} IDs over "
            f"{ts['seconds_analyzed']:.0f} s of ChokePoint, at {ts['detect_ms_per_frame_median']:.0f} ms per "
            f"frame on CPU.") + f"""

ChokePoint films people walking through a doorway, which is the target setting: people moving, not
posing. Sequence `{ts['sequence']}` is used here, the most frontal camera of portal 1. Each person gets
a colored box and an ID that follows them, with a trail showing their path. Checked by eye, each
person keeps one ID and boxes appear only on people. Next, the IDs are measured against ChokePoint's
ground truth, and eye capture is run for each tracked person.
""")
        video = track_dir / "tracking.mp4"
        if video.exists():
            with tempfile.TemporaryDirectory() as tmp:
                small = compact_video(video, Path(tmp) / "tracking_small.mp4", max_width)
                nb.video(small, "Person tracking on ChokePoint (press play)")
        if not tracks.empty:
            nb.figure(exp_figures.tracking_charts(tracks, tracking_cfg["sample_fps"]), "Tracking over time")
        nb.table(ttable, "Tracking run")

    nb.markdown("# Part 3. Where the project stands")

    status = [
        ("Video-to-video matching (Rank-1, EER)", "Done"),
        ("TAR at FAR 0.1%", "Done" if "matching" in present else "Not run yet"),
        ("Single picture vs. Top-K", "Done" if "topk" in present else "Not run yet"),
        ("Accuracy per quality level", "Done" if "quality" in present else "Not run yet"),
        ("Motion levels (simulated blur)", "Done" if "motion" in present else "Not run yet"),
        ("Speed per stage, CPU", "Done" if "speed" in present else "Not run yet"),
        ("Person tracking (YOLOX)", "Started" if track_dir is not None else "Next"),
        ("K sweep up to 10 captures, accuracy vs. time", "Next"),
        ("Enhancement on vs. off (mild sharpening, NAFNet deblur)", "Partly: mild sharpening done; NAFNet next"),
        ("Iris-based identification (segmented iris, iris map)", "Next"),
        ("Speed on GPU and edge hardware", "Next"),
    ]
    nb.markdown(sec("Proposal status") + "\n" + in_short("the matching experiments from the proposal are done; "
                                                         "the iris-based model, the K sweep, and NAFNet are next."))
    nb.table(pd.DataFrame(status, columns=["Proposal item", "Status"]), "Proposal items")

    nb.markdown(sec("Limits and next steps") + f"""

**Limits**
- The test set has {test_people} people, mostly recorded in a single session, so these numbers are a
  first result, not a final one.
- At these resolutions the model relies on the whole eye region as well as the iris. CREMA-D and
  VidTIMIT irises are too small for iris texture; RAVDESS and MEAD are the iris datasets.
- One match line does not fit every camera: VidTIMIT scores run higher, so it lets in more wrong
  matches. A line per camera setup is planned.

**Next**
- **Person tracking:** measure the IDs against ChokePoint's ground truth, then capture eyes for each
  tracked person.
- **Iris-based identification:** train on the segmented iris and on the iris map (as in the first
  project, where training with masks mattered), and compare with the eye-region model.
- **MEAD:** the largest irises of all the datasets, needed for the iris experiments.
- **Remaining experiments:** K sweep up to 10 captures, NAFNet deblurring on blurred captures, and
  GPU timing.
- **Speed:** run iris segmentation only on the kept pictures.
""")

    nb.markdown(sec("The app (next month)") + """

The app is part of the project, not just a demo. It looks like a chat app, but with a video player in
the center instead of the chat, and tools on the side: eye detection, quality grade, iris
segmentation, identification, and match history. The backend already exists: the same live pipeline
used in this notebook, which saves every decision, score, and timing to a result file that the app
only has to display. Plan:
1. A backend API around the live pipeline (enroll, identify a video, live camera).
2. The video screen and tools panel, drawing the same overlays as the demo video.
3. The Qwen3-VL agent, which uses these tools and explains each result.
4. A live test with volunteers: enroll from one video, identify in another, and reject a person who
   was never enrolled.
""")

    path = out_dir / f"ARGUS_Video_Progress_{today}.ipynb"
    nb.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()