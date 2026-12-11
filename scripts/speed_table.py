"""Processing speed of every finished upload in the app, for the paper's runtime table.

Reads the results from the running backend, so the app must be up. Prints the device and CPU,
one row per video, the medians, and the share of time spent in each stage.

Run: python -m scripts.speed_table
"""

import json
import os
import platform
import statistics
import urllib.request

API = "http://127.0.0.1:8800"


def get(path: str):
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.load(r)


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def count(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, (list, dict)):
        return len(value)
    return 0


def main():
    health = get("/api/health")
    print(f"Device: {health['device']}  CPU: {cpu_name()}  Cores: {os.cpu_count()}  ARGUS {health['version']}")
    print()
    head = f"{'Video':6} {'Length s':>9} {'Size':>10} {'Frames':>7} {'Proc s':>8} {'x real time':>12} {'ms/frame':>9} {'People':>7}"
    print(head)
    print("-" * len(head))

    speeds, per_frame, stages = [], [], {}
    for job in sorted(get("/api/jobs"), key=lambda j: j["created"]):
        if job["status"] != "done":
            continue
        r = get(f"/api/jobs/{job['id']}")["result"] or {}
        video_s, proc_s, frames = r.get("video_s") or 0, r.get("processing_s") or 0, count(r.get("frames"))
        if not video_s or not proc_s:
            continue
        speed = video_s / proc_s
        ms = proc_s / frames * 1000 if frames else 0.0
        speeds.append(speed)
        if frames:
            per_frame.append(ms)
        for name, sec in (r.get("seconds") or {}).items():
            stages[name] = stages.get(name, 0.0) + float(sec)
        size = "x".join(str(v) for v in r.get("size", [])) or "-"
        print(f"{job['code']:6} {video_s:9.1f} {size:>10} {frames:7d} {proc_s:8.1f} {speed:12.2f} {ms:9.1f} {len(r.get('people', [])):7d}")

    if not speeds:
        print("No finished videos with timing found.")
        return
    print()
    print(f"Videos: {len(speeds)}")
    print(f"Median speed: {statistics.median(speeds):.2f}x real time (above 1 is faster than the video plays)")
    if per_frame:
        print(f"Median time per processed frame: {statistics.median(per_frame):.1f} ms")
    total = sum(stages.values())
    if total:
        print()
        print("Share of time by stage:")
        for name, sec in sorted(stages.items(), key=lambda s: s[1], reverse=True):
            print(f"  {name:20} {sec:9.1f} s  {sec / total * 100:5.1f}%")


if __name__ == "__main__":
    main()