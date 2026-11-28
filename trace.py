"""JSON Lines writer for agent decisions and simulator results."""

import json
from pathlib import Path
from typing import Any


def write_trace(entries: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries),
        encoding="utf-8",
    )
