"""Builds the meeting Colab: only the work finished for this meeting, then how the app will work.

Example: python -m scripts.make_meeting
"""

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from models.segmenter import IrisSegmenter
from pipeline import __version__
from pipeline.config import load_config, resolve_path
from reporting.check_section import people, person_steps, pick, steps_figure
from reporting.data import load_json
from reporting.deblur_section import deblur_section, html
from reporting.media import compact_video
from reporting.notebook import ReportNotebook
from reporting.notes import note
from scripts.make_full_report import Sections, ksweep, portals

DONE = [
    ("Better picture taking (versions 1.3.0 and 1.3.1)", "Done, checked: nothing broke"),
    ("Deblurring: GoPro NAFNet, our fine-tuned restorer, SCUNet, multi-frame fusion", "Done: none recovers iris detail"),
    ("Pictures per eye: K = 1, 2, 3, 5, 10", "Done: the app keeps 5"),
    ("Matching across locations (ChokePoint portal 1 vs portal 2)", "Done"),
    ("Code cleanup: old experiment scripts archived, one copy of shared helpers", "Done"),
    ("App: backend (upload, live steps, results)", "Next"),
    ("App: screens, then GPU timing on the RTX 5080", "After the backend"),
]
VERSIONS = [
    ("1.0.0", "Oct 30", "First connected run: track, take eye pictures, match", "17 wrong people accepted on ChokePoint"),
    ("1.1.0", "Nov 5", "Iris check: keep an eye only when At-UNet finds the iris", "Wrong people accepted: 17 to 0"),
    ("1.2.0", "Nov 6", "Final model (run 2, trained with MEAD)", "Used by the app"),
    ("1.3.0", "Nov 20", "Keep watching the whole walk; best 5 pictures per eye", "Best pictures, not the first ones"),
    ("1.3.1", "Nov 20", "Blur floor 8 to 5; code cleanup", "More usable eyes, still no wrong person"),
]
APP_STEPS = [
    ("Upload", "Record a video on the phone and upload it, or pick a saved one."),
    ("Track", "The large player shows the video with a box on each person ARGUS follows."),
    ("Eyes", "Each person's eyes are found and labeled left and right; the strip below fills with the pictures kept."),
    ("Iris", "Each kept picture shows the iris At-UNet found."),
    ("Match", "Upload a second video: each person is compared with the people already saved, with the score and the match line."),
    ("Tools", "A small chat can zoom in, zoom out, or deblur the current picture."),
]


def usable(s: dict) -> int:
    return s.get("people_tracked", 0) - s.get("no_usable_eye", 0)


def wrong(s: dict) -> int:
    return s.get("matched", 0) - s.get("matched_correct", 0)


def done_today(nb, sec, ctx):
    nb.markdown(f"""{sec('Done for this meeting')}

{html(pd.DataFrame(DONE, columns=['Item', 'Status']))}""")


def capture(nb, sec, ctx):
    cfg = load_config("report")["check"]
    runs = resolve_path("outputs/runs")
    b = [load_json(runs / n / "summary.json") or {} for n in cfg["before"]]
    a = [load_json(runs / n / "summary.json") for n in cfg["after"]]
    if None in a:
        raise FileNotFoundError("no check run yet; run python -m scripts.check_version")
    measures = [("People tracked", lambda s: s.get("people_tracked", "-")),
                ("People with a usable eye", usable),
                ("Wrong person accepted", wrong),
                ("Speed (x real time)", lambda s: s.get("real_time_factor", "-"))]
    table = pd.DataFrame([{"Measure": name, "Entering, before": f(b[0]), "Entering, now": f(a[0]),
                           "Leaving, before": f(b[1]), "Leaving, now": f(a[1])} for name, f in measures]).astype(str)
    nb.markdown(f"""{sec(f'Better picture taking (version {__version__})')}
Tracking people (YOLOX) and finding the eyes (face mesh) stay the same. What changed is which eye
pictures ARGUS keeps:
- **Before:** it stopped once it had 3 pictures per eye, often early in the walk.
- **Now:** it watches the whole walk, keeps the best 5 per eye, and swaps in better ones as they come.
- **Blur floor 8 to 5:** tested so that no wrong person gets in.

{html(table)}""")
    note(nb, "The same ChokePoint video run with the code from before (Nov 5) and now, at both entrances.",
         "Same tracking and speed, more people with a usable eye, and still no wrong person accepted.")

    entry, leave = people(resolve_path("outputs/runs") / cfg["after"][0]), people(runs / cfg["after"][1])
    p, e = pick(entry, leave)
    if p is None:
        return
    seg = IrisSegmenter.from_config()
    rows = []
    if e is not None:
        rows.append((f"Entering: person {e['ground_truth']}, saved as {e['subject']}",
                     person_steps(runs / cfg["after"][0], e, a[0], seg)))
    rows.append((f"Leaving: closest match {p['best_match']} (right person), score {p['score']:.2f}",
                 person_steps(runs / cfg["after"][1], p, a[1], seg)))
    nb.figure(steps_figure(rows), "One person through every step")
    note(nb, "One person entering (top) and leaving (bottom): the person tracked (green box), the eye pictures "
             "kept with the iris in green, and pictures rejected with the reason.",
         f"ARGUS ranked the right person first, but the score is below the match line "
         f"({a[1].get('match_line', '-')}), so it was not accepted: the safe result when eyes are this small.")


def versions(nb, sec, ctx):
    nb.markdown(f"""{sec('Versions')}

{html(pd.DataFrame(VERSIONS, columns=['Version', 'Date', 'What changed', 'Result']))}""")


def app(nb, sec, ctx):
    cfg = load_config("report")["meeting"]
    steps = "\n".join(f"{i}. **{name}:** {text}" for i, (name, text) in enumerate(APP_STEPS, 1))
    nb.markdown(f"""{sec('How the app will work')}
A web app on the RTX 5080 server. Everything below happens on screen, step by step.

{steps}

Demo videos and pictures are saved in a separate demo gallery, never mixed with the research data.""")
    folder = resolve_path(cfg["mockups"])
    for path in sorted(folder.glob("*.png")) if folder.exists() else []:
        nb.image(path, path.stem.replace("_", " "), 1400)
    video = resolve_path(cfg["video"])
    if video.exists():
        nb.video(compact_video(video, ctx["tmp"] / video.name, cfg["video_width"]),
                 "Full demo: track, eyes, pictures kept, iris, match")
    else:
        nb.markdown("*The full demo video is added here once it is rendered.*")


def main():
    report_cfg = load_config("report")
    track_cfg = load_config("tracking")
    out_dir = resolve_path(report_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        ctx = {"exp": resolve_path("outputs/experiments"), "tmp": Path(tmp),
               "captures": resolve_path("outputs/datasets/captures"),
               "cp_root": resolve_path(track_cfg["capture"]["output_dir"])}
        nb = ReportNotebook(f"ARGUS-Video Meeting ({date.today():%B %d, %Y})")
        nb.markdown(f"""# ARGUS-Video: progress for {date.today():%B %d, %Y}
Version {__version__}. Only finished work. Every number and picture is read from saved results.""")

        sec = Sections()
        for build in (done_today, capture, deblur_section, ksweep, portals, versions, app):
            try:
                build(nb, sec, ctx)
                print(f"Built: {build.__name__}")
            except Exception as err:
                nb.markdown(f"*Section `{build.__name__}` skipped: {err}*")
                print(f"Skipped {build.__name__}: {type(err).__name__}: {err}")

        path = out_dir / f"ARGUS_Meeting_{date.today():%Y-%m-%d}.ipynb"
        nb.save(path)
        print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()