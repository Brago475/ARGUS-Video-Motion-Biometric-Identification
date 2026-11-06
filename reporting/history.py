"""Reads the key-number tables saved in earlier report notebooks, for the progress timeline."""

import json
import re
from pathlib import Path


def key_numbers(path: Path) -> dict[str, str]:
    """Measure -> result from a report's 'Key numbers' table; empty when the report is missing."""
    if not path.exists():
        return {}
    nb = json.loads(path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] != "code" or "Key numbers" not in "".join(cell["source"]).split("\n")[0]:
            continue
        for out in cell.get("outputs", []):
            text = out.get("data", {}).get("text/plain")
            if not text:
                continue
            rows = {}
            for line in "".join(text).splitlines()[1:]:
                parts = re.split(r"\s{2,}", line.strip())
                if len(parts) == 2:
                    rows[parts[0]] = parts[1]
            return rows
    return {}