"""Runs one video through every ARGUS-Video step and shows each step on any output: a saved
report notebook or a live Colab screen. Everything shown is recorded from the real pipeline."""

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


def main_person(people: dict):
    return max(people.values(), key=lambda p: (len(p.captures), len(p.boxes)))


def short(note: str) -> str:
    return note.split("(")[0].strip().replace("not clear enough: ", "")


def run_and_show(out, probe: Path, enroll: dict, probe_name: str = "", profile: str = "outputs/profiles/ravdess.yaml"):
    """out: anything with markdown, image, video, figure, and table methods."""
    live, track_cfg = load_config("live"), load_config("tracking")
    seg_cfg = load_config("segmentation")
    torch.set_num_threads(live["threads"])
    encoder = Encoder.from_checkpoint(resolve_path(live["model_dir"]) / "embedder.pt", live["device"])
    cfg = pipeline_config(resolve_path(profile))
    fps = track_cfg["sample_fps"]
    argus = ArgusRun(cfg, track_cfg, encoder, Gallery(), None)

    gallery = Gallery()
    for name, path in enroll.items():
        argus.gallery, argus.match_line = Gallery(), None
        people = argus.run(sample_frames(str(path), fps), "enroll")["people"]
        person = main_person(people) if people else None
        if person is None or not person.templates:
            out.markdown(f"*{name}: no usable eye in {Path(path).name}, not enrolled.*")
            continue
        gallery.enroll(name, person.templates, source=Path(path).name)
    out.markdown("**Enrolled:** " + ", ".join(f"{n} ({Path(p).name})" for n, p in enroll.items() if n in gallery.names))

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
    result = argus.run(sample_frames(str(probe), fps), "probe", on_frame=on_frame, on_eyes=on_eyes)
    if not result["people"]:
        out.markdown("**No person was found in this video.**")
        return None
    person = main_person(result["people"])
    line = encoder.threshold
    segmenter = IrisSegmenter.from_config()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out.markdown(f"## Step 0. The video\n{result['video_s']:.1f} seconds, read at {fps} frames per second.")
        out.video(compact_video(probe, tmp / "probe.mp4", 720), "Input video")

        mid = frames[len(frames) // 2]
        out.markdown("## Step 1. Find and track the person (YOLOX)\nYOLOX finds every person in each frame, and "
                     "the tracker keeps the same ID while they move.")
        path = tmp / "track.png"
        df.boxed(mid[2], [(f"person {pid}", box) for pid, box in mid[3]]).save(path)
        out.image(path, "Tracked person", 900)
        clip = df.tracking_clip([(img, [(f"person {pid}", b) for pid, b in boxes]) for _, _, img, boxes in frames],
                                tmp / "track.mp4")
        out.video(clip, "Tracking over the whole video")

        mine = [e for e in eye_log if e["pid"] == person.pid]
        if not mine:
            out.markdown("**No eyes were found on this person.**")
            return person
        first_kept = next((e for e in mine if e["accepted"]), mine[0])
        same_frame = [e for e in mine if e["frame"] == first_kept["frame"]]
        image = next(img for idx, _, img, _ in frames if idx == first_kept["frame"])
        out.markdown("## Step 2. Find the eyes (Face Mesh)\nInside the tracked person, Face Mesh finds the face "
                     "and both eyes. Each eye is cropped on its own.")
        path = tmp / "eyes.png"
        df.head_with_eyes(image, first_kept["box"], [(e["side"], e["bbox"]) for e in same_frame],
                          track_cfg["capture"]).save(path)
        out.image(path, "Both eyes found", 600)

        right = [e for e in mine if e["side"] == "right"] or mine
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
        out.markdown(f"## Step 3. Check every eye picture\nEvery eye picture is graded as it arrives. It is "
                     f"rejected for a blink, blur, looking away, or an iris that cannot be scanned. "
                     f"**{len(mine)} eye pictures checked, {int(counts.get('kept', 0))} kept.** "
                     "Shown in time order: green kept, red rejected with the reason.")
        out.image(df.decision_strip(items, tmp / "strip.png"), "Eye decisions", 1200)
        out.table(counts.rename_axis("Decision").reset_index(name="Eye pictures"), "Decisions for both eyes")

        caps = sorted(person.captures, key=lambda c: (c.side, c.timestamp))
        if not caps:
            out.markdown("**No eye passed every check, so ARGUS does not guess who this is.**")
            return person
        masks = segmenter.masks([c.crop for c in caps])
        maps = [unwrap(c.crop, m, c.iris_px or c.quality.measures["iris_diameter_px"], seg_cfg["mapping"])
                for c, m in zip(caps, masks)]
        rows = [(c.crop, m, imap,
                 f"{c.side} eye at {c.timestamp:.1f} s\ngrade {c.quality.grade}, "
                 f"sharpness {c.quality.measures['sharpness']:.0f}\niris {c.quality.measures['iris_diameter_px']:.0f} px")
                for c, m, imap in zip(caps, masks, maps)]
        out.markdown(f"## Step 4. Keep the best pictures\nOnly the clearest pictures are kept, best first, a "
                     f"moment apart so they are not copies: **{len(caps)} kept** for this person.")
        out.markdown("## Step 5 and 6. Segment the iris (At-UNet) and map it\nAt-UNet marks the iris in each kept "
                     "eye. The ring is then unrolled into a flat strip (the iris map); darker parts are hidden by "
                     "the eyelids.")
        out.image(df.kept_rows(rows, tmp / "kept.png"), "Kept eyes, iris, and iris map", 1100)

        names = [n for n, _ in person.top]
        scores = [s for _, s in person.top]
        out.markdown("## Step 7. Identify (ResNet50 + ArcFace)\nEach kept eye becomes a fingerprint of 512 numbers. "
                     "The fingerprint is compared with every enrolled person.")
        if names:
            out.figure(df.score_bars(names, scores, line, probe_name), "Scores")

        sec = result["seconds"]
        n = max(result["frames"], 1)
        matched = person.status == "matched"
        verdict = f"**{person.subject}** (score {person.score:.3f})" if matched else \
            (f"no match (closest {person.best}, score {person.score:.3f})" if names else "no one enrolled")
        truth = ""
        if probe_name:
            truth = f"| **True person** | {probe_name} ({'right' if (person.subject if matched else 'no match') == probe_name else 'not matched' if not matched else 'wrong'}) |\n"
        lead = scores[0] - scores[1] if len(scores) > 1 else 0.0
        out.markdown(f"""## Step 8. Result
| | |
|---|---|
| **Identified as** | {verdict} |
{truth}| **Above the match line by** | {(person.score or 0) - line:.3f} (line {line:.3f}) |
| **Lead over the next person** | {lead:.3f} |
| **Eye pictures checked / kept** | {len(mine)} / {len(caps)} |
| **Time for {result['video_s']:.1f} s of video** | {result['total_s']:.2f} s |
| **Per frame** | tracking {1000 * sec.get('track', 0) / n:.0f} ms, eyes {1000 * sec.get('eyes', 0) / n:.0f} ms, checks {1000 * sec.get('check', 0) / n:.0f} ms |""")

        headline = f"Identified: {person.subject}" if matched else "No match"
        detail = (f"Score {(person.score or 0):.3f}, match line {line:.3f}.  {len(mine)} eye pictures checked, "
                  f"{len(caps)} kept.  {result['total_s']:.1f} s for {result['video_s']:.1f} s of video.")
        eye_masks = segmenter.masks([e["crop"] for e in eye_log]) if eye_log else []
        video = df.full_video(frames, eye_log, eye_masks, person.pid, list(zip([c.crop for c in caps], masks, maps)),
                              person.top or [("none", 0.0)], line, probe_name, headline, detail,
                              tmp / "argus_all_steps.mp4")
        out.markdown("## All steps together\nThe whole system running on the video at half speed: YOLOX box "
                     "(orange), eye boxes (green kept, red rejected), each eye with its iris, the best pictures "
                     "collected, and the final match.")
        out.video(video, "ARGUS-Video, every step", 1100)
    return person


def header(out, extra: str = ""):
    out.markdown(f"# ARGUS-Video: one video, step by step\n{date.today():%B %d, %Y}. Everything below is "
                 "recorded from the real pipeline while it runs. " + extra)