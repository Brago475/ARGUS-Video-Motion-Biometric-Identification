"""Makes clean test videos (no ARGUS drawings) from the datasets on the Drive: 4 random people with
2 videos each, so every video has a real match, plus the ChokePoint entering and leaving pair.

Pairs: RAVDESS (same actor, two emotions), MEAD (same person, two emotions, front camera),
VidTIMIT (same person, head turns in session 1 and session 3, about a week apart), CREMA-D (same
actor, two sentences). Writes the videos and answer_key.txt to ~/argus-work/test_videos.
Reads the Drive only; nothing there is changed.

Run: python scripts/make_test_videos.py            (random people)
     python scripts/make_test_videos.py --seed 7   (the same people again)
"""

import argparse
import random
import shutil
import sys
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import drive_root, load_config  # noqa: E402

OUT = Path("~/argus-work/test_videos").expanduser()
CHOKEPOINT = Path("~/argus-work/demo_videos").expanduser()
VIDTIMIT_FPS = 25


def write_frames(frames, out: Path, fps: float) -> int:
    count = 0
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p") as w:
        for bgr in frames:
            w.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            count += 1
    return count


def video_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def ravdess(root: Path, rng: random.Random) -> list[tuple[str, bytes]]:
    """Two video-only clips of one actor with different emotions."""
    archives = sorted(root.glob("*.zip"))
    rng.shuffle(archives)
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            clips = [n for n in z.namelist() if n.endswith(".mp4") and PurePosixPath(n).name.startswith("02-")]
            by_emotion = defaultdict(list)
            for n in clips:
                by_emotion[PurePosixPath(n).name.split("-")[2]].append(n)
            if len(by_emotion) >= 2:
                a, b = rng.sample(sorted(by_emotion), 2)
                return [(PurePosixPath(n).name, z.read(n)) for n in (rng.choice(by_emotion[a]), rng.choice(by_emotion[b]))]
    raise SystemExit("RAVDESS: no actor with two emotions found")


def mead(root: Path, patterns: list[str], rng: random.Random) -> tuple[str, list[tuple[str, bytes]]]:
    """Two front-camera clips of one person with different emotions."""
    people = sorted(p for p in root.iterdir() if p.is_dir())
    rng.shuffle(people)
    for person in people:
        archive = next((p for pattern in patterns for p in sorted(person.glob(pattern))), None)
        if archive is None:
            continue
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".mp4") and "/front/" in f"/{m.name}"]
            by_emotion = defaultdict(list)
            for m in members:
                by_emotion[PurePosixPath(m.name).parts[-3]].append(m)
            if len(by_emotion) >= 2:
                a, b = rng.sample(sorted(by_emotion), 2)
                picks = [rng.choice(by_emotion[a]), rng.choice(by_emotion[b])]
                return person.name, [("_".join(PurePosixPath(m.name).parts[-3:]), tar.extractfile(m).read()) for m in picks]
    raise SystemExit("MEAD: no person with two front-camera emotions found")


def vidtimit(root: Path, rng: random.Random) -> tuple[str, list[tuple[str, list[np.ndarray]]]]:
    """Head-turn sequences of one person from session 1 and session 3."""
    archives = sorted(root.glob("*.zip"))
    rng.shuffle(archives)
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            folders = defaultdict(list)
            for n in z.namelist():
                if not n.endswith("/"):
                    folders[PurePosixPath(n).parent.name].append(n)
            if "head" in folders and "head3" in folders:
                out = []
                for name in ("head", "head3"):
                    frames = [cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR) for n in sorted(folders[name])]
                    out.append((name, [f for f in frames if f is not None]))
                return archive.stem, out
    raise SystemExit("VidTIMIT: no person with session 1 and session 3 head turns found")


def cremad(archive: Path, rng: random.Random) -> tuple[str, list[tuple[str, bytes]]]:
    """Two clips of one actor saying different sentences."""
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".flv")]
        by_actor = defaultdict(lambda: defaultdict(list))
        for m in members:
            actor, sentence = PurePosixPath(m.name).stem.split("_")[:2]
            by_actor[actor][sentence].append(m)
        actors = [a for a in sorted(by_actor) if len(by_actor[a]) >= 2]
        actor = rng.choice(actors)
        a, b = rng.sample(sorted(by_actor[actor]), 2)
        picks = [rng.choice(by_actor[actor][a]), rng.choice(by_actor[actor][b])]
        return actor, [(PurePosixPath(m.name).name, tar.extractfile(m).read()) for m in picks]


def main(seed: int):
    rng = random.Random(seed)
    cfg = load_config("datasets")
    drive = drive_root(cfg)
    sets = cfg["datasets"]
    OUT.mkdir(parents=True, exist_ok=True)
    key = [f"Test videos, seed {seed}. Upload video 1 of each pair first, then video 2: it should match video 1.", ""]

    def save_bytes(name: str, data: bytes, suffix: str) -> Path:
        path = OUT / name
        if suffix == ".mp4":
            path.write_bytes(data)
            return path
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            cap.release()
            write_frames(video_frames(Path(tmp.name)), path, fps)
        return path

    print("RAVDESS")
    clips = ravdess(drive / sets["ravdess"]["root"], rng)
    actor = clips[0][0].rsplit("-", 1)[-1].split(".")[0]
    for i, (name, data) in enumerate(clips, 1):
        save_bytes(f"pair1_ravdess_video{i}.mp4", data, ".mp4")
    key.append(f"Pair 1, RAVDESS actor {actor}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different emotion)")

    print("MEAD (large archive, this can take a few minutes)")
    person, clips = mead(drive / sets["mead"]["root"], sets["mead"]["archive_patterns"], rng)
    for i, (name, data) in enumerate(clips, 1):
        save_bytes(f"pair2_mead_video{i}.mp4", data, ".mp4")
    key.append(f"Pair 2, MEAD person {person}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different emotion)")

    print("VidTIMIT")
    person, seqs = vidtimit(drive / sets["vidtimit"]["root"], rng)
    fps = sets["vidtimit"].get("fps", VIDTIMIT_FPS)
    for i, (name, frames) in enumerate(seqs, 1):
        write_frames(frames, OUT / f"pair3_vidtimit_video{i}.mp4", fps)
    key.append(f"Pair 3, VidTIMIT person {person}: video1 = head turns, session 1; video2 = head turns, session 3 (same person, about a week later)")

    print("CREMA-D")
    c = sets["cremad"]
    actor, clips = cremad(drive / c["root"] / c["archive"], rng)
    for i, (name, data) in enumerate(clips, 1):
        save_bytes(f"pair4_cremad_video{i}.mp4", data, ".flv")
    key.append(f"Pair 4, CREMA-D actor {actor}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different sentence)")

    for i, name in enumerate(("P1E_S1_C1.mp4", "P1L_S1_C1.mp4"), 1):
        if (CHOKEPOINT / name).exists():
            shutil.copy2(CHOKEPOINT / name, OUT / f"pair5_chokepoint_video{i}.mp4")
    key.append("Pair 5, ChokePoint portal 1: video1 = people entering (P1E_S1_C1), video2 = the same people leaving (P1L_S1_C1), one person at a time")

    (OUT / "answer_key.txt").write_text("\n".join(key) + "\n")
    print()
    print("\n".join(key))
    for p in sorted(OUT.glob("*.mp4")):
        frames = int(cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"{p.name:<32}{p.stat().st_size / 1e6:>7.1f} MB{frames:>7} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=None, help="pick the same people again")
    args = parser.parse_args()
    main(args.seed if args.seed is not None else random.randrange(10_000))