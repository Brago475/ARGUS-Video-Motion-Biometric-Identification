"""Makes clean test videos (no ARGUS drawings) from the datasets on the Drive: a few random people
from each dataset with 2 videos each, so every video has a real match, plus the ChokePoint pairs.

Pairs: RAVDESS (same actor, two emotions), MEAD (same person, two emotions, front camera),
VidTIMIT (same person, head turns in session 1 and session 3, about a week apart), CREMA-D (same
actor, two sentences). ChokePoint: portal 1 entering and leaving, and the portal 2 crowd seen by two
cameras, when those clean videos exist. People from different pairs are different people, so any two
pairs also test "different person". Writes the videos and answer_key.txt to a new folder,
~/argus-work/test_videos_<seed>. Reads the Drive only; nothing there is changed.

Run: python scripts/make_test_videos.py                      (2 people per dataset)
     python scripts/make_test_videos.py --per 3              (3 people per dataset)
     python scripts/make_test_videos.py --seed 7             (the same people again)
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

WORK = Path("~/argus-work").expanduser()
CHOKEPOINT_PAIRS = [
    ("portal 1, people entering (P1E_S1_C1) and the same people leaving (P1L_S1_C1), one at a time",
     WORK / "demo_videos/P1E_S1_C1.mp4", WORK / "demo_videos/P1L_S1_C1.mp4"),
    ("portal 2 crowd, the same moment seen by camera 1 (P2E_S5_C1.1) and camera 2 (P2E_S5_C2.1)",
     WORK / "clean/P2E_S5_C1.1.mp4", WORK / "clean/P2E_S5_C2.1.mp4"),
]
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


def ravdess(root: Path, rng: random.Random, used: set) -> list[tuple[str, bytes]]:
    """Two video-only clips of one actor with different emotions."""
    archives = sorted(root.glob("*.zip"))
    rng.shuffle(archives)
    for archive in archives:
        if archive.stem in used:
            continue
        with zipfile.ZipFile(archive) as z:
            clips = [n for n in z.namelist() if n.endswith(".mp4") and PurePosixPath(n).name.startswith("02-")]
            by_emotion = defaultdict(list)
            for n in clips:
                by_emotion[PurePosixPath(n).name.split("-")[2]].append(n)
            if len(by_emotion) >= 2:
                used.add(archive.stem)
                a, b = rng.sample(sorted(by_emotion), 2)
                return [(PurePosixPath(n).name, z.read(n)) for n in (rng.choice(by_emotion[a]), rng.choice(by_emotion[b]))]
    raise SystemExit("RAVDESS: no actor with two emotions found")


def mead(root: Path, patterns: list[str], rng: random.Random, used: set) -> tuple[str, list[tuple[str, bytes]]]:
    """Two front-camera clips of one person with different emotions."""
    people = sorted(p for p in root.iterdir() if p.is_dir() and p.name not in used)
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
                used.add(person.name)
                a, b = rng.sample(sorted(by_emotion), 2)
                picks = [rng.choice(by_emotion[a]), rng.choice(by_emotion[b])]
                return person.name, [("_".join(PurePosixPath(m.name).parts[-3:]), tar.extractfile(m).read()) for m in picks]
    raise SystemExit("MEAD: no person with two front-camera emotions found")


def vidtimit(root: Path, rng: random.Random, used: set) -> tuple[str, list[tuple[str, list[np.ndarray]]]]:
    """Head-turn sequences of one person from session 1 and session 3."""
    archives = sorted(root.glob("*.zip"))
    rng.shuffle(archives)
    for archive in archives:
        if archive.stem in used:
            continue
        with zipfile.ZipFile(archive) as z:
            folders = defaultdict(list)
            for n in z.namelist():
                if not n.endswith("/"):
                    folders[PurePosixPath(n).parent.name].append(n)
            if "head" in folders and "head3" in folders:
                used.add(archive.stem)
                out = []
                for name in ("head", "head3"):
                    frames = [cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR) for n in sorted(folders[name])]
                    out.append((name, [f for f in frames if f is not None]))
                return archive.stem, out
    raise SystemExit("VidTIMIT: no person with session 1 and session 3 head turns found")


def cremad(archive: Path, rng: random.Random, used: set) -> tuple[str, list[tuple[str, bytes]]]:
    """Two clips of one actor saying different sentences."""
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".flv")]
        by_actor = defaultdict(lambda: defaultdict(list))
        for m in members:
            actor, sentence = PurePosixPath(m.name).stem.split("_")[:2]
            by_actor[actor][sentence].append(m)
        actors = [a for a in sorted(by_actor) if len(by_actor[a]) >= 2 and a not in used]
        actor = rng.choice(actors)
        used.add(actor)
        a, b = rng.sample(sorted(by_actor[actor]), 2)
        picks = [rng.choice(by_actor[actor][a]), rng.choice(by_actor[actor][b])]
        return actor, [(PurePosixPath(m.name).name, tar.extractfile(m).read()) for m in picks]


def main(seed: int, per: int):
    rng = random.Random(seed)
    cfg = load_config("datasets")
    drive = drive_root(cfg)
    sets = cfg["datasets"]
    out = WORK / f"test_videos_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    key = [f"Test videos, seed {seed}. Upload video 1 of each pair first, then video 2: it should match video 1.",
           "People in different pairs are different people.", ""]
    n = 0

    def save_bytes(name: str, data: bytes, suffix: str) -> Path:
        path = out / name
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

    used = set()
    for _ in range(per):
        n += 1
        print(f"Pair {n}: RAVDESS")
        clips = ravdess(drive / sets["ravdess"]["root"], rng, used)
        actor = clips[0][0].rsplit("-", 1)[-1].split(".")[0]
        for i, (_, data) in enumerate(clips, 1):
            save_bytes(f"pair{n:02d}_ravdess_video{i}.mp4", data, ".mp4")
        key.append(f"Pair {n}, RAVDESS actor {actor}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different emotion)")

    used = set()
    for _ in range(per):
        n += 1
        print(f"Pair {n}: MEAD (large archive, this can take a few minutes)")
        person, clips = mead(drive / sets["mead"]["root"], sets["mead"]["archive_patterns"], rng, used)
        for i, (_, data) in enumerate(clips, 1):
            save_bytes(f"pair{n:02d}_mead_video{i}.mp4", data, ".mp4")
        key.append(f"Pair {n}, MEAD person {person}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different emotion)")

    used = set()
    fps = sets["vidtimit"].get("fps", VIDTIMIT_FPS)
    for _ in range(per):
        n += 1
        print(f"Pair {n}: VidTIMIT")
        person, seqs = vidtimit(drive / sets["vidtimit"]["root"], rng, used)
        for i, (_, frames) in enumerate(seqs, 1):
            write_frames(frames, out / f"pair{n:02d}_vidtimit_video{i}.mp4", fps)
        key.append(f"Pair {n}, VidTIMIT person {person}: video1 = head turns, session 1; video2 = head turns, session 3 (same person, about a week later)")

    used = set()
    c = sets["cremad"]
    for _ in range(per):
        n += 1
        print(f"Pair {n}: CREMA-D")
        actor, clips = cremad(drive / c["root"] / c["archive"], rng, used)
        for i, (_, data) in enumerate(clips, 1):
            save_bytes(f"pair{n:02d}_cremad_video{i}.mp4", data, ".flv")
        key.append(f"Pair {n}, CREMA-D actor {actor}: video1 = {clips[0][0]}, video2 = {clips[1][0]} (same person, different sentence)")

    for text, first, second in CHOKEPOINT_PAIRS:
        if not (first.exists() and second.exists()):
            print(f"ChokePoint {text}: clean videos not found, skipped")
            continue
        n += 1
        for i, src in enumerate((first, second), 1):
            shutil.copy2(src, out / f"pair{n:02d}_chokepoint_video{i}.mp4")
        key.append(f"Pair {n}, ChokePoint {text} (same people)")

    (out / "answer_key.txt").write_text("\n".join(key) + "\n")
    print()
    print("\n".join(key))
    for p in sorted(out.glob("*.mp4")):
        frames = int(cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"{p.name:<36}{p.stat().st_size / 1e6:>7.1f} MB{frames:>7} frames")
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=None, help="pick the same people again")
    parser.add_argument("--per", type=int, default=2, help="people per dataset (default 2)")
    args = parser.parse_args()
    main(args.seed if args.seed is not None else random.randrange(10_000), max(1, args.per))