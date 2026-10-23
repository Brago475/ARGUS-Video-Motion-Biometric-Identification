"""Builds a Colab notebook whose results are stored as cell outputs, so it opens without running."""

import base64
import io
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output


class ReportNotebook:
    def __init__(self, title: str):
        self.nb = new_notebook()
        self.nb.metadata = {
            "colab": {"name": title, "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        }

    def markdown(self, text: str):
        self.nb.cells.append(new_markdown_cell(text.strip()))

    def _output_cell(self, label: str, data: dict):
        cell = new_code_cell(source=f"#@title {label}",
                             outputs=[new_output("display_data", data=data)])
        cell.metadata["cellView"] = "form"
        self.nb.cells.append(cell)

    def figure(self, fig, label: str):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        self._output_cell(label, {"image/png": base64.b64encode(buf.getvalue()).decode(),
                                  "text/plain": label})

    def image(self, path, label: str, max_width: int = 1400):
        """Embed an image file, downscaled to max_width."""
        img = cv2.imread(str(path))
        if img is None:
            return
        if img.shape[1] > max_width:
            scale = max_width / img.shape[1]
            img = cv2.resize(img, (max_width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            self._output_cell(label, {"image/png": base64.b64encode(buf.tobytes()).decode(),
                                      "text/plain": label})

    def video(self, path, label: str, width: int = 960):
        """Embed an MP4 so it plays inside the notebook."""
        data = base64.b64encode(Path(path).read_bytes()).decode()
        html = f'<video controls width="{width}" src="data:video/mp4;base64,{data}"></video>'
        self._output_cell(label, {"text/html": html, "text/plain": label})

    def table(self, df, label: str):
        html = df.to_html(index=False, border=0, na_rep="-", float_format=lambda v: f"{v:,.2f}")
        self._output_cell(label, {"text/html": html, "text/plain": df.to_string(index=False)})

    def save(self, path):
        nbformat.write(self.nb, str(path))