        """Experiment E: time spent in each stage of the live pipeline on this machine.

Reads test videos through the live capture loop (with early stop), then embeds
and searches synthetic galleries of several sizes.

Example: python -m scripts.exp_speed
"""

import math
import os
import platform
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from experiments.data import dataset_pipeline_cfg, experiments_config, load_encoder, print_table, save_results
from loaders.registry import get_loader
from models.segmenter import IrisSegmenter
from pipeline.capture import CaptureSession
from pipeline.config import drive_root, load_config, load_splits, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames

FRAME_STAGES = ["read_frame", "find_eyes", "grade", "segment"]


class QuotaReached(Exception):
    """Raised from the loader filter once enough videos were chosen, to stop scanning Drive."""


def time_video(source, cfg, encoder, segmenter, galleries) -> dict:
    t = defaultdict(float)
    frames, read_until = 0, 0.0
    session = CaptureSession(cfg)
    with EyeDetector() as detector:
        stream = iter(sample_frames(source, cfg["sampling"]["fps"]))
        while True:
            t0 = time.perf_counter()
            frame = next(stream, None)
            t1 = time.perf_counter()
            if frame is None:
                break
            eyes = detector.detect(frame.image)
            t2 = time.perf_counter()
            session.observe(eyes, frame.timestamp, frame.index)
            t3 = time.perf_counter()
            if eyes:
                segmenter.masks([e.crop for e in eyes])
            t4 = time.perf_counter()
            t["read_frame"] += t1 - t0
            t["find_eyes"] += t2 - t1
            t["grade"] += t3 - t2
            t["segment"] += t4 - t3
            frames += 1
            read_until = frame.timestamp
            if session.complete:
                break
    session.finalize()

    t0 = time.perf_counter()
    templates = {}
    for side, caps in session.captures.items():
        if caps:
            v = encoder.embed([c.crop for c in caps]).mean(axis=0)
            templates[side] = v / (np.linalg.norm(v) + 1e-12)
    t["embed"] = time.perf_counter() - t0

    for size, gallery in galleries.items():
        t0 = time.perf_counter()
        if templates:
            scores = np.mean([gallery @ v for v in templates.values()], axis=0)
            int(np.argmax(scores))
        t[f"search_{size}"] = time.perf_counter() - t0
    return {"frames": frames, "read_until_s": read_until, "stopped_early": session.complete, **t}


def main():
    cfg = experiments_config()
    scfg = cfg["speed"]
    live = load_config("live")
    torch.set_num_threads(live["threads"])
    data_cfg = load_config("datasets")
    splits = load_splits(data_cfg)["datasets"]
    encoder = load_encoder(live["device"])
    segmenter = IrisSegmenter.from_config(live["device"])

    rng = np.random.default_rng(scfg["seed"])
    dim = encoder.settings["embedding_dim"]
    galleries = {}
    for size in scfg["gallery_sizes"]:
        g = rng.standard_normal((size, dim)).astype(np.float32)
        galleries[size] = g / np.linalg.norm(g, axis=1, keepdims=True)

    records = []
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    quota = scfg["videos_per_dataset"]
    for name in scfg["datasets"]:
        members = {s for s, sp in splits[name].items() if sp == cfg["split"]}
        per_subject = max(1, math.ceil(quota / len(members)))
        seen, chosen = Counter(), [0]

        def want(record):
            if chosen[0] >= quota:
                raise QuotaReached
            if record.subject_id not in members or seen[record.subject_id] >= per_subject:
                return False
            seen[record.subject_id] += 1
            chosen[0] += 1
            return True

        pipe_cfg = dataset_pipeline_cfg(name)
        loader = get_loader(name)
        done = 0
        try:
            for record, source in tqdm(loader.iter_videos(data_cfg["datasets"][name], drive_root(data_cfg),
                                                          work_dir, want), desc=name, unit="video"):
                records.append({"dataset": name, "video_id": record.video_id,
                                **time_video(source, pipe_cfg, encoder, segmenter, galleries)})
                done += 1
                if done >= quota:
                    break
        except QuotaReached:
            pass
        print(f"{name}: timed {done} videos")

    videos = pd.DataFrame(records)
    search_cols = [f"search_{s}" for s in scfg["gallery_sizes"]]
    videos["total_s"] = videos[FRAME_STAGES + ["embed", search_cols[0]]].sum(axis=1)

    rows = []
    for stage in FRAME_STAGES:
        per_frame = 1000 * videos[stage] / videos["frames"].clip(lower=1)
        rows.append({"stage": stage, "unit": "ms per frame", "mean": per_frame.mean(),
                     "median": per_frame.median(), "p95": per_frame.quantile(0.95),
                     "share_of_total": float(videos[stage].sum() / videos["total_s"].sum())})
    for stage in ["embed"] + search_cols:
        ms = 1000 * videos[stage]
        rows.append({"stage": stage, "unit": "ms per video", "mean": ms.mean(), "median": ms.median(),
                     "p95": ms.quantile(0.95),
                     "share_of_total": float(videos[stage].sum() / videos["total_s"].sum())
                     if stage in ("embed", search_cols[0]) else None})
    stages = pd.DataFrame(rows)

    device = {"machine": platform.machine(), "processor": platform.processor(), "cores": os.cpu_count(),
              "torch_threads": torch.get_num_threads(), "device": str(encoder.device)}
    summary = {"videos": len(videos), "frames_per_video_mean": float(videos["frames"].mean()),
               "seconds_read_mean": float(videos["read_until_s"].mean()),
               "total_s_mean": float(videos["total_s"].mean()),
               "total_s_median": float(videos["total_s"].median()),
               "total_s_p95": float(videos["total_s"].quantile(0.95)),
               "stopped_early": float(videos["stopped_early"].mean())}
    out = save_results("speed", {"device": device, "summary": summary, "gallery_note":
                                 "search galleries are random unit vectors, used for timing only",
                                 "stages": rows}, {"stages": stages, "videos": videos})
    print(device)
    print_table(stages)
    print(summary)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()