"""User-declared ML_Lab data paths and their current UI capabilities.

The selected path is workflow state. File inspection may validate the user's
choice, but it does not infer or silently replace that choice.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from ml_lab.experiments import ExperimentStore


DATA_PATH_MODES = (
    {
        "id": "tabular",
        "label": "Standard tabular matrix",
        "description": "Rows are observations and columns are variables in a CSV or TSV table.",
        "entry_endpoint": "data_lab",
        "structured_tools": False,
    },
    {
        "id": "native_hierarchical",
        "label": "Native hierarchical source",
        "description": "JSON, XML, or another supported structured file whose source has nested records or branches.",
        "entry_endpoint": "workbench_structured",
        "structured_tools": True,
    },
    {
        "id": "header_hierarchy",
        "label": "Flattened hierarchy in column names",
        "description": "A CSV or TSV table whose column names encode levels such as tests/prr.",
        "entry_endpoint": "data_lab",
        "structured_tools": True,
    },
    {
        "id": "related_files",
        "label": "Related data across files",
        "description": "Information is distributed across multiple tables and related by a key or shared identifier.",
        "entry_endpoint": "data_lab",
        "structured_tools": False,
    },
    {
        "id": "embedded_test_records",
        "label": "Tabular data with embedded test records",
        "description": "A CSV or TSV field contains nested test instances and their attributes, such as a JSON array in a cell.",
        "entry_endpoint": "data_lab",
        "structured_tools": True,
    },
)
_MODE_BY_ID = {item["id"]: item for item in DATA_PATH_MODES}


def data_path_mode_ids() -> frozenset[str]:
    return frozenset(_MODE_BY_ID)


def get_data_path_mode(project_root: str | Path, instance_id: str) -> str | None:
    store = ExperimentStore(Path(project_root))
    try:
        with store._connection() as db:
            row = db.execute(
                "SELECT mode FROM mlwb_data_path_mode WHERE instance_id=?", (instance_id,)
            ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return None
        raise
    return row["mode"] if row and row["mode"] in _MODE_BY_ID else None


def set_data_path_mode(project_root: str | Path, instance_id: str, mode: str) -> str:
    if mode not in _MODE_BY_ID:
        raise ValueError("Choose one of the listed data paths.")
    store = ExperimentStore(Path(project_root))
    updated_at = datetime.now(timezone.utc).isoformat()
    with store._connection(write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS mlwb_data_path_mode (
            instance_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
        db.execute("""INSERT INTO mlwb_data_path_mode(instance_id, mode, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET
            mode=excluded.mode, updated_at=excluded.updated_at""",
            (instance_id, mode, updated_at))
    return mode


def supports_structured_tools(mode: str | None) -> bool:
    selected = _MODE_BY_ID.get(mode or "")
    return bool(selected and selected["structured_tools"])


def data_path_mode_record(mode: str | None) -> dict | None:
    selected = _MODE_BY_ID.get(mode or "")
    return dict(selected) if selected else None
