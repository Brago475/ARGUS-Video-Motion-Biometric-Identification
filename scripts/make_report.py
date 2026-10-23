"""Builds the progress report as a Colab notebook with all results stored inside it.

Every number comes from result files: splits.json, capture manifests, quality
profiles, model metrics.json files, live evaluation reports, the segmentation
check, the demo run, and the experiment results. The frame-by-frame example
runs the capture loop on one test video, so Drive must be mounted unless
--no-timeline is given.

Example: python -m scripts.make_report
"""

import argparse
from datetime import date

import pandas as pd

from loaders.registry import get_loader
from pipeline.capture import CaptureSession
from pipeline.config import (captures_dir, drive_root, load_config, pipeline_config,
                             profile_path, resolve_path)
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames
from reporting import data, exp_figures, figures, progress
from reporting.notebook import ReportNotebook

PIPELINE_STEPS = [
    ("Video or camera in, sampled at a fixed rate", "Done"),
    ("Find and follow each person (YOLOX with tracking IDs)", "Next"),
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


def add_experiments(nb, sec, exp_root, present):
    nb.markdown(sec("Proposal experiments") + """

These are the experiments promised in the proposal. All of them use the same unseen test people
and the same rule as the main results: each person is enrolled from their first video and searched
for in their other videos. Each experiment has its own script and result file in
`outputs/experiments/`.
""")
    if not present:
        nb.markdown("_No experiment results yet._")
        return

    if "matching" in present:
        table, unreliable, consistent, roc, _ = progress.matching_tables(exp_root)
        nb.markdown(f"""
### {progress.EXPERIMENTS['matching']}
How often the right person is accepted (TAR) when the system is allowed only a fixed share of
wrong accepts (FAR). The proposal asks for TAR at FAR 0.1%.
{"The Rank-1 recomputed here matches the training evaluation, so the setup is the same." if consistent
 else "**Warning:** the Rank-1 recomputed here differs from the training evaluation."}
""")
        nb.table(table, "Verification on unseen test people")
        if unreliable:
            nb.markdown("Too few wrong-person comparisons to trust: " + ", ".join(unreliable) + ".")
        if not roc.empty:
            nb.figure(exp_figures.roc_det(roc), "ROC and DET curves")

    if "topk" in present:
        topk = progress.topk_table(exp_root)
        nb.markdown(f"""
### {progress.EXPERIMENTS['topk']}
Each probe video uses only its best K captures per eye. K = 1 is a single picture.
Enrollment always uses all captures.
""")
        nb.table(topk, "Accuracy by number of captures per eye")
        nb.figure(exp_figures.topk_lines(topk), "Rank-1 and EER vs. K")

    if "quality" in present:
        nb.markdown(f"""
### {progress.EXPERIMENTS['quality']}
Each probe capture is matched on its own against the same eye of every enrolled person, then
the results are grouped by the capture's grade and by iris size level.
""")
        for name, table in progress.quality_tables(exp_root).items():
            nb.table(table, f"By {name}")

    if "motion" in present:
        motion = progress.motion_table(exp_root)
        nb.markdown(f"""
### {progress.EXPERIMENTS['motion']}
Probe captures get straight-line motion blur of growing length, in random directions, to model
faster movement. Enrollment stays clean. The last column shows how many blurred captures the
quality grader would have skipped, which is what the live system does instead of guessing.
""")
        nb.table(motion, "Accuracy as motion blur grows")
        nb.figure(exp_figures.motion_lines(motion), "Motion blur results")

    if "speed" in present:
        res, stages, summary = progress.speed_tables(exp_root)
        d = res["device"]
        nb.markdown(f"""
### {progress.EXPERIMENTS['speed']}
Measured on the project server: {d['cores']} CPU cores, {d['torch_threads']} threads, device
`{d['device']}`, no GPU. Search times use galleries of random signatures, for timing only.
""")
        nb.table(summary, "Per video")
        nb.table(stages, "Per stage")
        nb.figure(exp_figures.speed_bars(stages), "Time per frame by stage")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-timeline", action="store_true")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    report_cfg = load_config("report")
    live_cfg = load_config("live")
    captures_root = captures_dir(data_cfg)
    outputs = resolve_path(data_cfg["paths"]["outputs"])
    models_root = resolve_path(live_cfg["model_dir"]).parent
    reports_dir = outputs / "reports"
    check_dir = outputs / "checks" / "segmentation"
    demo_dir = progress.latest_demo(resolve_path(load_config("demo")["output_dir"]))
    exp_root = resolve_path(load_config("experiments")["output_dir"])
    out_dir = resolve_path(report_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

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

    today = date.today().isoformat()
    sec = Sections()
    nb = ReportNotebook(report_cfg["title"])
    nb.markdown(f"""
# {report_cfg['title']}
**{today}**

ARGUS-Video identifies a moving person from video by their eyes: it follows the person, waits for
clear shots of each eye, skips unclear ones with a reason, segments and maps the iris, and matches
the person against enrolled people. Every number, table, chart, and video in this notebook was
generated by `scripts/make_report.py` from the project's result files, so nothing was typed by hand.
All cells already contain their outputs; nothing needs to run.
""")

    done = [
        f"**Datasets:** {int(overview['People'].sum())} people across {len(names)} open video datasets "
        f"({', '.join(names)}), stored in one Google Drive folder that the server reads without copying.",
        f"**Splits:** every person is in exactly one of train ({int(overview['Train'].sum())}), "
        f"validation ({int(overview['Val'].sum())}), or test ({int(overview['Test'].sum())}), frozen in a file.",
        f"**Capture loop:** {int(overview['Captures'].sum()):,} eye captures, each judged on five quality "
        f"factors, with a reason recorded for every skipped eye.",
    ]
    if chosen:
        row = results[results["Run"] == chosen].iloc[0]
        done.append(f"**Identification model:** ResNet50 + ArcFace trained on Kaggle, "
                    f"{row['Test Rank-1 (%)']:.2f}% Rank-1 and {row['Test EER (%)']:.2f}% EER on "
                    f"{int(overview['Test'].sum())} people it never saw.")
    if not seg.empty:
        done.append("**Iris segmentation from the first project:** the At-UNet trained in the first ARGUS "
                    "project on UBIRIS.v2 iris masks is reused without retraining, and was checked on the "
                    "video captures.")
    done.append("**Iris mapping:** the segmented iris ring is unwrapped into a flat strip (rubber sheet model).")
    if demo_dir is not None:
        done.append("**What ARGUS sees:** a video that shows every step on a real test video, from tracking "
                    "to the final match, with all numbers also saved to a result file for the app.")
    if not live.empty:
        done.append("**Live pipeline:** the same code the app will use, tested end to end with timing.")
    if present:
        done.append("**Proposal experiments run:** " + "; ".join(present.values()) + ".")
    nb.markdown(sec("Progress summary") + "\n" + "\n".join(f"- {d}" for d in done))

    nb.markdown(sec("The pipeline") + "\nEach step and where it stands.")
    nb.table(pd.DataFrame(PIPELINE_STEPS, columns=["Step", "Status"]), "Pipeline steps")

    nb.markdown(sec("Datasets and splits") + """

Every person is assigned to exactly one of train, validation, or test, balanced by sex, and the
assignment is frozen in a file. Test people are never used for training or for choosing settings.
""")
    nb.table(overview, "Datasets and subject-disjoint splits")

    nb.markdown(sec("Quality grading") + """

Eye-open, head-turn, and gaze limits are the same for every dataset. Iris size and sharpness
depend on the camera, so their limits are measured from each dataset's own training videos
(5th percentile for medium, median for high). If an eye never becomes clear in a video, its best
crops are kept and labeled as fallback, so nobody is silently dropped from the data.
""")
    nb.table(profiles, "Calibrated thresholds per dataset")

    nb.markdown(sec("What the captures look like"))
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
            nb.markdown(sec("Frame by frame: waiting for clear shots") + f"""

Video `{record.video_id}` (a test person). Each frame is judged as it arrives. Unclear crops
are skipped with the reason; clear ones are captured. {ending}
""")
            nb.figure(figures.timeline_strip(entries), "Right eye decisions over time")
            nb.table(decisions, "Every decision in this video")

    nb.markdown(sec("Capture results"))
    nb.table(stats, "Capture statistics per dataset")

    if not seg.empty:
        nb.markdown(sec("Iris segmentation from the first project") + """

The first ARGUS project trained an At-UNet (a U-Net with a ResNet34 encoder) on operator-drawn iris
masks from UBIRIS.v2. Those weights are reused here as they are, with no retraining. To check that
it works on video captures, it was run on samples from each dataset and compared with the iris
circle that MediaPipe measures. "Mask on the iris" is how much of what it marks is really iris.
"Iris circle filled" stays below 100% because eyelids cover part of the iris, and the mask
correctly leaves those parts out. Iris size levels: under 20 px is tracking only, 20 to 30 px is
borderline, 30 px and above shows usable iris texture.
""")
        nb.table(seg, "At-UNet on video captures")
        for sheet in sorted(check_dir.glob("*_masks.png")):
            nb.image(sheet, f"Segmentation samples: {sheet.stem.replace('_masks', '')}")

        nb.markdown(sec("Iris mapping") + """

After segmentation, the ring between the pupil and the outer iris edge is unwrapped into a flat
strip (Daugman's rubber sheet model). The top of the strip is the pupil edge and the bottom is
the outer iris edge; dark parts are hidden by the eyelids. Mapping makes irises comparable even
when the pupil size or the distance changes. It is shown in the demo below and will be tested as
an input to the identification model.
""")

    if demo_dir is not None:
        r, summary, matches = progress.demo_tables(demo_dir)
        nb.markdown(sec("What ARGUS sees") + f"""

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
        frames = sorted(demo_dir.glob("frame_*.png"))
        if frames:
            nb.image(frames[len(frames) // 2], "A frame from the middle of the video")
        if (demo_dir / "result.png").exists():
            nb.image(demo_dir / "result.png", "Result screen")
        nb.table(summary, "Result")
        nb.table(matches, "Similarity to every enrolled person")

    if runs:
        trained = results[results["Best epoch"] > 0]
        control = results[results["Best epoch"] == 0]
        first = next(iter(runs.values()))
        nb.markdown(sec("Identification model") + f"""

ResNet50 + ArcFace on color eye crops, one class per eye per person.
Training used {first['train']['subjects']} people ({first['train']['captures']:,} captures).
The control row is the same network with no training at all, to show how much training adds.
The best epoch is chosen on validation data only.
""")
        nb.table(results, "Results on unseen test people")
        nb.figure(figures.results_bars(results), "Rank-1 and EER by run")
        nb.figure(figures.per_dataset_bars(per_dataset), "Rank-1 by dataset")

        notes = []
        if not control.empty and chosen:
            c = control.iloc[0]
            t = results[results["Run"] == chosen].iloc[0]
            notes.append(f"Training raised test Rank-1 from {c['Test Rank-1 (%)']:.2f}% to "
                         f"{t['Test Rank-1 (%)']:.2f}% and lowered EER from {c['Test EER (%)']:.2f}% to "
                         f"{t['Test EER (%)']:.2f}%, about {c['Test EER (%)'] / t['Test EER (%)']:.1f} "
                         f"times fewer errors at the decision threshold.")
            notes.append(f"The untrained control already reaches {c['Test Rank-1 (%)']:.2f}%, which shows "
                         f"that telling these people apart from the eye region within one session is "
                         f"easier than iris recognition alone.")
        if len(trained) > 1:
            errors = {r_["Run"]: round(r_["Test probes"] * (100 - r_["Test Rank-1 (%)"]) / 100)
                      for _, r_ in trained.iterrows()}
            listed = ", ".join(f"{k}: {v}" for k, v in errors.items())
            notes.append(f"Wrong top matches on {int(trained['Test probes'].iloc[0])} test videos: {listed}. "
                         f"This comes from one training run each, so the difference between "
                         f"enhancement settings is not treated as a real gain until repeated with "
                         f"more seeds.")
        if chosen:
            notes.append(f"Model in use: **{chosen}**, chosen on validation results, never on test results.")
        nb.markdown("\n".join(f"- {n}" for n in notes))
        nb.table(per_dataset, "Test results by dataset")

    if not live.empty:
        nb.markdown(sec("Live pipeline") + """

The same code the application uses, run on test videos: each person is enrolled from one
video and identified in their other videos. Times are on the server's CPU, without a GPU,
and do not include downloading the video.
""")
        nb.table(live, "Live pipeline accuracy and speed")

    add_experiments(nb, sec, exp_root, present)

    status = [
        ("Video-to-video matching (Rank-1, EER)", "Done"),
        ("TAR at FAR 0.1%", "Done" if "matching" in present else "Running"),
        ("Single picture vs. Top-K", "Done" if "topk" in present else "Running"),
        ("Accuracy per quality level", "Done" if "quality" in present else "Running"),
        ("Motion levels (simulated blur)", "Done" if "motion" in present else "Running"),
        ("Speed per stage, CPU", "Done" if "speed" in present else "Running"),
        ("K sweep up to 10 captures, accuracy vs. time", "Next"),
        ("Enhancement on vs. off (mild sharpening, NAFNet deblur)", "Partly: mild sharpening done; NAFNet next"),
        ("Iris-based identification (segmented iris, iris map)", "Next"),
        ("Person tracking (YOLOX) and ChokePoint", "Next"),
        ("Speed on GPU and edge hardware", "Next"),
    ]
    nb.markdown(sec("Proposal status"))
    nb.table(pd.DataFrame(status, columns=["Proposal item", "Status"]), "Proposal items")

    test_people = int(overview["Test"].sum())
    nb.markdown(sec("Limits and next steps") + f"""

**Limits**
- The test set has {test_people} people, mostly recorded in a single session, so these numbers
  are a first result, not a final one.
- At these resolutions the model relies on the whole eye region as well as the iris. CREMA-D and
  VidTIMIT irises are too small for iris texture; RAVDESS and MEAD are the iris datasets.
- So far the system follows one person who faces the camera. People walking past a camera need
  person tracking, which is next.

**Next**
- **Person tracking:** YOLOX finds each person and a tracker keeps an ID on each one, then
  ChokePoint, where people walk through doorways past several cameras.
- **Iris-based identification:** train on the segmented iris and on the iris map (as in the first
  project, where training with masks mattered), and compare with the eye-region model.
- **MEAD:** the largest irises of all the datasets, needed for the iris experiments.
- **Remaining experiments:** K sweep up to 10 captures, NAFNet deblurring on blurred captures, and
  GPU timing.
""")

    nb.markdown(sec("The app (next month)") + """

The app is part of the project, not just a demo. It looks like a chat app, but with a video player
in the center instead of the chat, and tools on the side: eye detection, quality grade, iris
segmentation, identification, and match history. The backend already exists: the same live
pipeline used in this notebook, which saves every decision, score, and timing to a result file that
the app only has to display. Plan:
1. A backend API around the live pipeline (enroll, identify a video, live camera).
2. The video screen and tools panel, drawing the same overlays as the demo video.
3. The Qwen3-VL agent, which uses these tools and explains each result.
4. A live test with volunteers: enroll from one video, identify in another, and reject a person
   who was never enrolled.
""")

    path = out_dir / f"ARGUS_Video_Progress_{today}.ipynb"
    nb.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()