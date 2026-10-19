"""Builds a Colab notebook whose results are stored as cell outputs, so it opens without running."""

import base64
import io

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

    def table(self, df, label: str):
        html = df.to_html(index=False, border=0, na_rep="-", float_format=lambda v: f"{v:,.2f}")
        self._output_cell(label, {"text/html": html, "text/plain": df.to_string(index=False)})

    def save(self, path):
        nbformat.write(self.nb, str(path))