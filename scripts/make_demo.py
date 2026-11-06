"""Builds the step-by-step demo Colab: one video through every step of ARGUS-Video, each step in
its own cell (video, tracking, eyes, every eye decision, best captures, iris, iris map, identify,
result), then one video of every step running together. Everything shown is recorded from the
real pipeline while it runs.

Example: python -m scripts.make_demo
"""

import argparse
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import torch

from models.encoder import Encoder
from models.segmenter import IrisSegmenter
from pipeline.argus import ArgusRun
from pipeline.config import load_config, pipeline_config, resolve_path
from pipeline.frames import sample_frames
from pipeline.gallery import Gallery
from pipeline.iris_map import unwrap
from reporting import demo_figures as df
from reporting.media import compact_video
from reporting.notebook import ReportNotebook

VIDEOS = Path("~/argus-work/test_videos").expanduser()
ENROLL = {"Actor 09": VIDEOS / "02-01-01-01-01-01-09.mp4", "Actor 15": VIDEOS / "02-01-03-01-01-01-15.mp4",
          "Actor 16": VIDEOS / "02-01-01-01-01-01-16.mp4", "Actor 24": VIDEOS / "02-01-01-01-01-01-24.mp4"}


def main_person(people: dict):
    return max(people.values(), key=lambda p: (len(p.captures), len(p.boxes)))


def short(note: str) -> str:
    note = note.split("(")[0].strip()
    return note.replace("not clear enough: ", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", default="outputs/demo/ravdess_ravdess_09/probe.mp4")
    parser.add_argument("--probe-name", default="Actor 09")
    parser.add_argument("--profile", default="outputs/profiles/ravdess.yaml")
    args = parser.parse_args()

    live, track_cfg = load_config("live"), load_config("tracking")
    seg_cfg = load_config("segmentation")
    torch.set_num_threads(live["threads"])
    encoder = Encoder.from_checkpoint(resolve_path(live["model_dir"]) / "embedder.pt", live["device"])
    cfg = pipeline_config(resolve_path(args.profile))
    fps = track_cfg["sample_fps"]
    argus = ArgusRun(cfg, track_cfg, encoder, Gallery(), None)

    gallery = Gallery()
    for name, path in ENROLL.items():
        if not path.exists():
            raise SystemExit(f"Missing enrollment video {path}")
        argus.gallery, argus.match_line = Gallery(), None
        person = main_person(argus.run(sample_frames(str(path), fps), "enroll")["people"])
        gallery.enroll(name, person.templates, source=path.name)
        print(f"Enrolled {name} from {path.name} ({len(person.captures)} eye pictures)")

    frames, eye_log = [], []

    def on_frame(frame, tracks):
        frames.append((frame.index, frame.timestamp, frame.image.copy(),
                       [(int(tr.track_id), tuple(float(v) for v in tr.box)) for tr in tracks]))

    def on_eyes(frame, pid, box, eyes, made):
        for k, d in enumerate(made):
            if eyes and d.side in ("right", "left"):
                eye_log.append({"t": frame.timestamp, "frame": frame.index, "pid": pid, "box": box,
                                "bbox": eyes[k].bbox, "crop": eyes[k].crop, "side": d.side,
                                "accepted": d.accepted, "note": d.note})

    argus.gallery, argus.match_line = gallery, encoder.threshold
    probe = resolve_path(args.probe)
    result = argus.run(sample_frames(str(probe), fps), "probe", on_frame=on_frame, on_eyes=on_eyes)
    person = main_person(result["people"])
    line = encoder.threshold
    print(f"Probe: {person.status} {person.subject}, score {person.score:.3f}, line {line:.3f}")

    segmenter = IrisSegmenter.from_config()
    nb = ReportNotebook("ARGUS-Video step by step")
    nb.markdown(f"""# ARGUS-Video: one video, step by step
{date.today():%B %d, %Y}. Everything below was recorded from the real pipeline while it processed this
video. The person was **never seen in training**. Four test people are enrolled, each from a
**different** video; this video is the one to identify. A video of every step running together is at the end.""")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        nb.markdown(f"## Step 0. The video\n{result['video_s']:.1f} seconds, read at {fps} frames per second.")
        nb.video(compact_video(probe, tmp / "probe.mp4", 720), "Input video")

        mid = frames[len(frames) // 2]
        nb.markdown("## Step 1. Find and track the person (YOLOX)\nYOLOX finds every person in each frame, and "
                    "the tracker keeps the same ID while they move.")
        path = tmp / "track.png"
        df.boxed(mid[2], [(f"person {pid}", box) for pid, box in mid[3]]).save(path)
        nb.image(path, "Tracked person", 900)
        clip = df.tracking_clip([(img, [(f"person {pid}", b) for pid, b in boxes]) for _, _, img, boxes in frames],
                                tmp / "track.mp4")
        nb.video(clip, "Tracking over the whole video")

        mine = [e for e in eye_log if e["pid"] == person.pid]
        first_kept = next((e for e in mine if e["accepted"]), mine[0])
        same_frame = [e for e in mine if e["frame"] == first_kept["frame"]]
        image = next(img for idx, _, img, _ in frames if idx == first_kept["frame"])
        nb.markdown("## Step 2. Find the eyes (Face Mesh)\nInside the tracked person, Face Mesh finds the face "
                    "and both eyes. Each eye is cropped on its own.")
        path = tmp / "eyes.png"
        df.head_with_eyes(image, first_kept["box"], [(e["side"], e["bbox"]) for e in same_frame],
                          track_cfg["capture"]).save(path)
        nb.image(path, "Both eyes found", 600)

        right = [e for e in mine if e["side"] == "right"]
        step = max(1, len(right) // 24)
        items = []
        for e in right[::step][:24]:
            if e["accepted"]:
                items.append((e["crop"], "kept", df.KEPT, e["t"]))
            elif e["note"].startswith(("a clearer", "not better")):
                items.append((e["crop"], "fine, a clearer one kept", df.NEUTRAL, e["t"]))
            else:
                items.append((e["crop"], short(e["note"]), df.REJECTED, e["t"]))
        counts = pd.Series([("kept" if e["accepted"] else short(e["note"]).split(",")[0]) for e in mine]).value_counts()
        nb.markdown(f"## Step 3. Check every eye picture\nEvery eye picture is graded as it arrives. It is "
                    f"rejected for a blink, blur, looking away, or an iris that cannot be scanned. "
                    f"**{len(mine)} eye pictures checked, {int(counts.get('kept', 0))} kept.** "
                    "Right eye shown in time order: green kept, red rejected with the reason.")
        nb.image(df.decision_strip(items, tmp / "strip.png"), "Every right-eye decision", 1200)
        nb.table(counts.rename_axis("Decision").reset_index(name="Eye pictures"), "Decisions for both eyes")

        caps = sorted(person.captures, key=lambda c: (c.side, c.timestamp))
        masks = segmenter.masks([c.crop for c in caps])
        maps = [unwrap(c.crop, m, c.iris_px or c.quality.measures["iris_diameter_px"], seg_cfg["mapping"])
                for c, m in zip(caps, masks)]
        rows = [(c.crop, m, imap,
                 f"{c.side} eye at {c.timestamp:.1f} s\ngrade {c.quality.grade}, "
                 f"sharpness {c.quality.measures['sharpness']:.0f}\niris {c.quality.measures['iris_diameter_px']:.0f} px")
                for c, m, imap in zip(caps, masks, maps)]
        nb.markdown(f"## Step 4. Keep the best pictures\nOnly the clearest pictures are kept, best first, a "
                    f"moment apart so they are not copies: **{len(caps)} kept** for this person.")
        nb.markdown("## Step 5 and 6. Segment the iris (At-UNet) and map it\nAt-UNet marks the iris in each kept "
                    "eye. The ring is then unrolled into a flat strip (the iris map); darker parts are hidden by "
                    "the eyelids.")
        nb.image(df.kept_rows(rows, tmp / "kept.png"), "Kept eyes, iris, and iris map", 1100)

        names = [n for n, _ in person.top]
        scores = [s for _, s in person.top]
        nb.markdown("## Step 7. Identify (ResNet50 + ArcFace)\nEach kept eye becomes a fingerprint of 512 numbers. "
                    "The fingerprint is compared with every enrolled person.")
        nb.figure(df.score_bars(names, scores, line, args.probe_name), "Scores")

        sec = result["seconds"]
        n = max(result["frames"], 1)
        matched = person.status == "matched"
        verdict = f"**{person.subject}** (score {person.score:.3f})" if matched else \
            f"no match (best {person.best}, score {person.score:.3f})"
        lead = scores[0] - scores[1] if len(scores) > 1 else 0.0
        nb.markdown(f"""## Step 8. Result
| | |
|---|---|
| **Identified as** | {verdict} |
| **True person** | {args.probe_name} ({'right' if person.subject == args.probe_name else 'wrong'}) |
| **Above the match line by** | {person.score - line:.3f} (line {line:.3f}) |
| **Lead over the next person** | {lead:.3f} |
| **Eye pictures checked / kept** | {len(mine)} / {len(caps)} |
| **Time for {result['video_s']:.1f} s of video (CPU)** | {result['total_s']:.2f} s |
| **Per frame** | tracking {1000 * sec.get('track', 0) / n:.0f} ms, eyes {1000 * sec.get('eyes', 0) / n:.0f} ms, checks {1000 * sec.get('check', 0) / n:.0f} ms |
| **Per person** | identify {1000 * sec.get('embed', 0):.0f} ms, match {1000 * sec.get('match', 0):.1f} ms |""")

        headline = f"Identified: {person.subject}" if matched else "No match"
        detail = (f"Score {person.score:.3f}, match line {line:.3f}.  {len(mine)} eye pictures checked, "
                  f"{len(caps)} kept.  {result['total_s']:.1f} s on CPU for {result['video_s']:.1f} s of video.")
        eye_masks = segmenter.masks([e["crop"] for e in eye_log]) if eye_log else []
        video = df.full_video(frames, eye_log, eye_masks, person.pid, list(zip([c.crop for c in caps], masks, maps)),
                              person.top, line, args.probe_name, headline, detail, tmp / "argus_all_steps.mp4")
        nb.markdown("## All steps together\nThe whole system running on the video at half speed: YOLOX box "
                    "(orange), eye boxes (green kept, red rejected), each eye with its iris, the best pictures "
                    "collected, and the final match.")
        nb.video(video, "ARGUS-Video, every step", 1100)

    out = resolve_path("outputs/reports") / f"ARGUS_Video_Demo_{date.today():%Y-%m-%d}.ipynb"
    nb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()