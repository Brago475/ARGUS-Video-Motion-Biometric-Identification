# %% [markdown]
# # ARGUS Live Testing
#
# This notebook shows, step by step, what ARGUS-Video does with a video:
#
# 1. **The video:** the input
# 2. **Taking pictures:** a few still pictures per second
# 3. **Finding and grading the eyes:** four quality checks for every eye
# 4. **Eye mapping:** what the system measures, drawn on the best picture
# 5. **When an eye can't be used:** what gets rejected and why
# 6. **The eye pictures:** the best ones, ready for identification
# 7. **Speed:** how long each step takes
#
# Run the cells from top to bottom with Shift + Enter.
# To try another video, change `VIDEO` in the next cell.

# %%
# Settings: change these to try another video
VIDEO = "data/stock_test.mp4"   # path from the project folder
SAMPLE_FPS = 5                  # pictures taken per second
RELAXED_SIZE = True             # True for phone or stock video, False for iris camera video

import os
import sys
import time
from pathlib import Path

# find the project folder (the one that has pipeline/ in it)
ROOT = Path.cwd()
while not (ROOT / "pipeline").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Video, display

from pipeline.frames import extract_frames, video_info
from pipeline.eye_detect import EyeDetector
from pipeline.quality import assess
from pipeline.visualize import (draw_eye_map, eye_zoom, face_landmarks,
                                no_face_banner, is_usable, reason_text)
from grade_video import save_summary

# grade_video sends charts to files only; switch back so charts show here
# %matplotlib inline

VIDEO_PATH = ROOT / VIDEO
COLORS = {"high": "#0ca30c", "medium": "#fab219", "low": "#d03b3b"}


def show(img_bgr, title="", size=(12, 6)):
    plt.figure(figsize=size)
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    plt.title(title, loc="left")
    plt.axis("off")
    plt.show()


print("Project folder:", ROOT)
print("Video:", VIDEO, "| found:", VIDEO_PATH.exists())

# %% [markdown]
# ## 1. The video
# This is the input: a person moving in normal conditions, filmed from a distance.

# %%
info = video_info(str(VIDEO_PATH))
print(f"{info['width']}x{info['height']}  |  {info['fps']:.0f} FPS  |  "
      f"{info['duration']:.1f} seconds  |  {info['frame_count']} frames")
display(Video(os.path.relpath(VIDEO_PATH, Path.cwd()), width=720))

# %% [markdown]
# ## 2. Taking pictures
# A video has too many frames to check them all, so ARGUS takes a few pictures per second.
# Frames in between are skipped without being fully opened, which keeps this step fast.

# %%
t0 = time.perf_counter()
frames = extract_frames(str(VIDEO_PATH), sample_fps=SAMPLE_FPS)
t_frames = time.perf_counter() - t0
print(f"Took {len(frames)} pictures ({SAMPLE_FPS} per second) in {t_frames:.2f} s")

picks = frames[:: max(1, len(frames) // 12)][:12]
fig, axes = plt.subplots(3, 4, figsize=(16, 7))
for ax, f in zip(axes.flat, picks):
    ax.imshow(cv2.cvtColor(cv2.resize(f.image, (480, 270)), cv2.COLOR_BGR2RGB))
    ax.set_title(f"{f.timestamp:.1f} s", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Finding and grading the eyes
# In every picture, ARGUS looks for the face and both eyes. Each eye gets four checks:
#
# | Check | What it catches |
# |---|---|
# | Sharpness | Blur from movement or focus |
# | Iris size | Person too far away |
# | Openness | Blinks |
# | Visibility | Head turned or eye hidden |
#
# The grade is the **worst** of the four, because one bad check is enough to ruin the picture.
# High and medium eyes are **usable**. Low eyes are **not usable**.

# %%
detector = EyeDetector()
rows, crops, no_face = [], {}, []
t_detect = t_quality = 0.0
for f in frames:
    t0 = time.perf_counter()
    eyes = detector.detect(f.image)
    t_detect += time.perf_counter() - t0
    if not eyes:
        no_face.append(f)
    for e in eyes:
        t0 = time.perf_counter()
        q = assess(e.crop, e.iris_radius_px, e.openness, e.visibility, relaxed_size=RELAXED_SIZE)
        t_quality += time.perf_counter() - t0
        crops[(f.index, e.side)] = e.crop_resized
        rows.append(dict(frame=f.index, time_s=round(f.timestamp, 2), eye=e.side, grade=q.grade,
                         usable=is_usable(q.grade), score=round(q.score, 3),
                         sharpness=round(q.sharpness, 1), iris_radius_px=round(q.iris_radius_px, 1),
                         openness=round(q.openness, 3), visibility=round(q.visibility, 3),
                         limiting_factor=q.limiting_factor))
detector.close()

df = pd.DataFrame(rows)
df["grade_rank"] = df.grade.map({"high": 2, "medium": 1, "low": 0})
df["reason"] = df.apply(lambda r: "" if r.usable else reason_text(r.limiting_factor), axis=1)

n_found = len(frames) - len(no_face)
print(f"Face found in {n_found} of {len(frames)} pictures ({100 * n_found / len(frames):.0f}%)")
print(f"Eyes checked: {len(df)}")
print(f"  Usable:     {df.usable.sum()}  {df[df.usable].grade.value_counts().to_dict()}")
print(f"  Not usable: {(~df.usable).sum()}")
for reason, count in df[~df.usable].reason.value_counts().items():
    print(f"     {reason}: {count}")
print(f"Median iris radius: {df.iris_radius_px.median():.1f} px (NIST recommends at least 60 px)")
df.drop(columns="grade_rank").head(10)

# %% [markdown]
# ## 4. Eye mapping
# The best picture, with what ARGUS measures drawn on it:
# - **Yellow circle:** edge of the iris. **Red dot:** center of the iris
# - **Blue dots:** eye corners. **Pink dots:** eyelids
# - **Box:** the area cut out as the eye picture, colored by grade (green high, yellow medium, red low)
# - **Red X:** the eye is not usable, with the reason written next to it

# %%
def eye_results(frame_index):
    """Grade and limiting factor for each eye in one picture."""
    sub = df[df.frame == frame_index].set_index("eye")
    return sub[["grade", "limiting_factor"]].to_dict("index")


best = df.sort_values(["grade_rank", "score"], ascending=False).iloc[0]
frame = next(f for f in frames if f.index == best.frame)
results = eye_results(best.frame)
pts = face_landmarks(frame.image)  # find the face once, reuse it for both pictures

show(draw_eye_map(frame.image, results, pts), f"Best picture: {best.time_s:.1f} s", size=(14, 8))
zoom = eye_zoom(frame.image, results, pts)
if zoom is not None:
    show(zoom, "Zoom on the eyes", size=(14, 6))

# %% [markdown]
# ## 5. When an eye can't be used
# ARGUS does not guess. If an eye is blurry, too far, closed, or turned away, it is marked
# **NOT USABLE** with the reason, and it is not sent to identification.
# If there is no face at all, the picture is skipped.

# %%
bad = df[~df.usable]
if len(bad):
    # one example for each reason
    for reason, group in bad.groupby("reason"):
        ex = group.sort_values("score").iloc[0]
        f = next(f for f in frames if f.index == ex.frame)
        z = eye_zoom(f.image, eye_results(ex.frame))
        if z is not None:
            show(z, f"Not usable ({reason}): {ex.time_s:.1f} s, {ex.eye} eye", size=(12, 5))
else:
    print("Every eye in this video was usable.")

if no_face:
    f = no_face[len(no_face) // 2]
    show(no_face_banner(f.image), f"No face found: {f.timestamp:.1f} s "
         f"({len(no_face)} pictures like this were skipped)", size=(12, 7))
else:
    print("A face was found in every picture.")

# %% [markdown]
# ## 6. The eye pictures
# These are the eye pictures that will go to the identification model.
# The best usable ones come first. The rejected ones show the reason.

# %%
ranked = df.sort_values(["grade_rank", "score"], ascending=False)

good = ranked[ranked.usable].head(16)
if len(good):
    fig, axes = plt.subplots(2, 8, figsize=(18, 5.5))
    for ax, (_, r) in zip(axes.flat, good.iterrows()):
        ax.imshow(cv2.cvtColor(crops[(r.frame, r.eye)], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r.time_s:.1f}s {r.eye}\n{r.grade} ({r.score:.2f})", fontsize=9, color=COLORS[r.grade])
    for ax in axes.flat:
        ax.axis("off")
    plt.suptitle(f"Usable: best {len(good)} of {ranked.usable.sum()}", x=0.01, ha="left")
    plt.tight_layout()
    plt.show()

rejected = ranked[~ranked.usable].tail(8)
if len(rejected):
    fig, axes = plt.subplots(1, 8, figsize=(18, 3))
    for ax, (_, r) in zip(axes.flat, rejected.iterrows()):
        ax.imshow(cv2.cvtColor(crops[(r.frame, r.eye)], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r.time_s:.1f}s {r.eye}\n{r.reason}", fontsize=9, color=COLORS["low"])
    for ax in axes.flat:
        ax.axis("off")
    plt.suptitle(f"Not usable: worst {len(rejected)} of {(~ranked.usable).sum()}", x=0.01, ha="left")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 7. Speed
# Speed is the main goal of the project, so every step is timed.

# %%
out = ROOT / "outputs" / Path(VIDEO).stem
out.mkdir(parents=True, exist_ok=True)
save_summary(df, ranked.head(5), crops, out / "summary.png", Path(VIDEO).name)
show(cv2.imread(str(out / "summary.png")), "", size=(14, 8))

n = len(frames)
timing = pd.DataFrame({
    "step": ["taking pictures", "finding eyes", "grading", "total"],
    "ms per picture": [1000 * t_frames / n, 1000 * t_detect / n, 1000 * t_quality / n,
                       1000 * (t_frames + t_detect + t_quality) / n],
}).round(1)
print(f"Speed: about {1000 / timing['ms per picture'].iloc[-1]:.0f} pictures per second on this machine")
timing

# %% [markdown]
# ## What comes next
# - **Phase 2:** load the trained ARGUS model and turn each usable eye picture into an iris code
# - **Phase 3:** match a person in one video (Building A) to another video (Building B)
# - **Phase 4:** improve blurry and small eye pictures so fewer are rejected