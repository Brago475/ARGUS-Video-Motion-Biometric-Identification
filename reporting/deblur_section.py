"""Deblur section of the full report: the four tools tried on real blurry eye pictures, and the decision.

Every number is read from saved result files: the deblur options comparison, the fusion runs,
the portal matching with GoPro off and on, and the fine-tuned restorer's training metrics.
"""

import json
from pathlib import Path

import pandas as pd

RESTORER_METRICS = Path("~/argus-models/restorer-2026-11-19/restore_run1/metrics.json").expanduser()


def html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, na_rep="-", escape=False)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def pct(v) -> str:
    return "-" if v is None or pd.isna(v) else f"{100 * float(v):.1f}%"


def cross_rank1(totals: pd.DataFrame):
    row = totals[totals["kind"] == "cross_portal"] if not totals.empty else totals
    return None if row.empty else row["rank1_pooled"].iloc[0]


def fusion_summary(restore: Path) -> dict:
    frames = []
    for path in sorted(restore.glob("fusion_*.csv")):
        df = pd.read_csv(path)
        used = "frames_aligned" if "frames_aligned" in df else "frames_used"
        frames.append(pd.DataFrame({"share": df[used] / df["frames_read"], "score": df["median_align_score"]}))
    if not frames:
        return {}
    all_rows = pd.concat(frames, ignore_index=True)
    return {"eyes": len(all_rows), "share": all_rows["share"].mean(), "score": all_rows["score"].median()}


def deblur_section(nb, sec, ctx):
    exp, restore = ctx["exp"], ctx["exp"] / "restore"
    opts = read_csv(restore / "deblur_options.csv").set_index("option") if (restore / "deblur_options.csv").exists() else pd.DataFrame()
    off, on = cross_rank1(read_csv(exp / "portals" / "totals.csv")), cross_rank1(read_csv(exp / "portals_nafnet" / "totals.csv"))
    metrics = json.loads(RESTORER_METRICS.read_text()) if RESTORER_METRICS.exists() else None
    fusion = fusion_summary(restore)

    def sharp(name):
        return f"{opts.loc[name, 'sharpness_before']:.0f} to {opts.loc[name, 'sharpness_after']:.0f}" if name in opts.index else "-"

    rows = [
        ("GoPro NAFNet (off the shelf)", "Official motion-deblur model (Chen et al., ECCV 2022)",
         f"Cross-location Rank-1 {pct(off)} off, {pct(on)} on. Sharpness {sharp('GoPro NAFNet')}. "
         "Enlarged crops broke into colored noise.", "Rejected: no gain in matching"),
        ("ARGUS restorer (NAFNet fine-tuned by us)", "Trained on our eye pictures with fake walking blur and an identity check",
         (f"On fake damage, Rank-1 {pct(metrics['best']['rank1_damaged'])} to {pct(metrics['best']['rank1_restored'])}. "
          if metrics else "") + "On real ChokePoint eyes, almost no visible change.",
         "Rejected: does not carry over to real footage"),
        ("SCUNet (real-world denoiser)", "Blind denoiser for noisy, compressed photos (Zhang et al., 2023)",
         f"Sharpness {sharp('SCUNet, real size')}: the noise is gone, but so are the edges.",
         "Rejected: smooths away the little detail there is"),
        ("Multi-frame fusion (ours)", "Lines up the same eye in neighboring frames and combines them",
         (f"{100 * fusion['share']:.0f}% of neighboring frames lined up (median score {fusion['score']:.2f}) "
          f"over {fusion['eyes']} eyes. " if fusion else "") + "Cleaner, slightly softer; mild sharpening brings edges back.",
         "Usable cleanup, but no iris detail recovered"),
    ]
    table = pd.DataFrame(rows, columns=["Tool", "What it is", "Result on real blurry eyes", "Verdict"])

    nb.markdown(sec("Phase 5: making blurry eye pictures usable") + f"""
People walk past the camera, which is not in front of their faces, so many eye pictures from the video
come out blurry or noisy. We tried four ways to make them usable **before** the ResNet scan, with one
rule: clean up what is there, never invent detail that could change who the eye belongs to.

{html(table)}

**Conclusion.** On ChokePoint the whole eye is only 20 to 30 pixels wide, so the detail that makes an
iris unique was never recorded. Single-picture tools can only sharpen noise or smooth it away, and
anything that makes these eyes look sharp would have to invent detail. **Decision:** instead of
deblurring, improve the capture step so ARGUS keeps the best eye pictures from the whole walk, and
use a camera close enough to record the iris (the phone demo).""")
    nb.image(restore / "deblur_options.png", "Same blurry eyes: as taken, GoPro NAFNet, SCUNet", 1400)
    fusion_sheet = restore / "fusion_b10_entry.png"
    if fusion_sheet.exists():
        nb.image(fusion_sheet, "Multi-frame fusion: as taken, combined frames, and after mild sharpening", 1400)