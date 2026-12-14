from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return target


def local_csv_path(path: str | Path) -> Path:
    """Give pandas a filesystem path, never a URL-like transport string.

    Path alone is insufficient: pandas stringifies it and can still treat
    e.g. ``https:/...`` or ``file:/...`` as a URL. Making it absolute before
    handing it to pandas preserves filename-based compression inference and
    relative local paths without allowing pandas to choose a URL backend.
    OS-mounted filesystems remain outside application-level enforcement.
    """
    return Path(path).expanduser().absolute()
