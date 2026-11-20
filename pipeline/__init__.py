"""ARGUS-Video pipeline. The version is read from the VERSION file at the project root."""

from pathlib import Path

__version__ = (Path(__file__).resolve().parent.parent / "VERSION").read_text().strip()