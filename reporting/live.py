"""Live output for Colab: the same methods as the report notebook, shown on screen as they run,
plus a helper to pull RAVDESS clips straight from their zip files."""

import base64
import os
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display


class LiveDisplay:
    def markdown(self, text: str):
        display(Markdown(text))

    def image(self, path, label: str = "", max_width: int = 1400):
        display(Image(filename=str(path), width=max_width))

    def video(self, path, label: str = "", width: int = 960):
        data = base64.b64encode(Path(path).read_bytes()).decode()
        display(HTML(f'<video controls width="{width}"><source src="data:video/mp4;base64,{data}" type="video/mp4"></video>'))

    def figure(self, fig, label: str = ""):
        display(fig)
        plt.close(fig)

    def table(self, frame, label: str = ""):
        display(frame)


def ravdess_clip(archives: Path, actor: str, clip: str, out_dir: Path) -> Path:
    """Extracts one RAVDESS video, e.g. actor '09', clip '02-01-03-01-01-01', from its actor zip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{clip}-{actor}.mp4"
    target = out_dir / name
    if not target.exists():
        with zipfile.ZipFile(Path(archives) / f"Video_Speech_Actor_{actor}.zip") as zf:
            member = next((n for n in zf.namelist() if n.endswith(name)), None)
            if member is None:
                raise FileNotFoundError(f"{name} is not in Video_Speech_Actor_{actor}.zip")
            target.write_bytes(zf.read(member))
    return target