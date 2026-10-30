"""Reads ChokePoint ground truth: eye positions per frame, with person IDs shared across all sequences."""

import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

COLUMNS = ["frame", "person", "left_x", "left_y", "right_x", "right_y"]


def read_groundtruth(archive: Path, sequence: str) -> pd.DataFrame:
    """One row per person per frame where their eyes are marked."""
    member = f"groundtruth/{sequence}.xml"
    with tarfile.open(archive, "r:xz") as tar:
        try:
            data = tar.extractfile(member).read()
        except KeyError:
            raise SystemExit(f"No ground truth for {sequence} in {archive.name}")

    rows = []
    for frame in ET.fromstring(data).iter("frame"):
        number = int(frame.get("number"))
        for person in frame.iter("person"):
            left, right = person.find("leftEye"), person.find("rightEye")
            if left is None or right is None:
                continue
            rows.append({
                "frame": number, "person": person.get("id"),
                "left_x": float(left.get("x")), "left_y": float(left.get("y")),
                "right_x": float(right.get("x")), "right_y": float(right.get("y")),
            })
    return pd.DataFrame(rows, columns=COLUMNS)