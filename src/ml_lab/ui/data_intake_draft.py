"""Persistent, mode-bound source review for the guided data intake flow."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from ml_lab.experiments import ExperimentStore


_TABULAR_MODES = {"tabular", "header_hierarchy", "embedded_test_records"}
def _paths_for_mode(root: Path, mode: str, raw_paths: str) -> list[tuple[Path, str]]:
    from .data_path_modes import data_path_mode_ids
    from .structured_source_intake import project_source

    if mode not in data_path_mode_ids():
        raise ValueError("Choose one of the listed data paths before selecting a source.")
    if not isinstance(raw_paths, str):
        raise ValueError("Enter a project-local source path.")
    entries = [line.strip() for line in raw_paths.splitlines() if line.strip()]
    expected_count = "at least two" if mode == "related_files" else "one"
    if mode == "related_files" and len(entries) < 2:
        raise ValueError("Related data requires at least two CSV/TSV source files.")
    if mode != "related_files" and len(entries) != 1:
        raise ValueError(f"This data path requires {expected_count} source file.")

    root = Path(root).expanduser().resolve()
    resolved: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for value in entries:
        selected, relative = project_source(root, value)
        suffix = selected.suffix.casefold()
        if mode in _TABULAR_MODES or mode == "related_files":
            if suffix not in {".csv", ".tsv"}:
                raise ValueError("The selected data path accepts CSV/TSV files only.")
        elif mode == "native_hierarchical" and suffix not in {".json", ".xml"}:
            raise ValueError("The native hierarchical path accepts JSON/XML files only.")
        if relative in seen:
            raise ValueError(f"Source was selected more than once: {relative}")
        seen.add(relative)
        resolved.append((selected, relative))
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_summary(path: Path, relative: str) -> dict:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"JSON contains a duplicate object key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"JSON contains a non-finite number: {value}")

    try:
        payload = json.loads(
            raw.decode("utf-8-sig"), object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        return {
            "path": str(path), "relative_path": relative, "sha256": digest,
            "size_bytes": len(raw), "format": "JSON", "parse_status": "failed",
            "error": f"{type(exc).__name__}: {exc}", "warnings": [],
        }
    except ValueError as exc:
        return {
            "path": str(path), "relative_path": relative, "sha256": digest,
            "size_bytes": len(raw), "format": "JSON", "parse_status": "failed",
            "error": str(exc), "warnings": [],
        }
    kind = "object" if isinstance(payload, dict) else "array" if isinstance(payload, list) else "scalar"
    count = len(payload) if isinstance(payload, (dict, list)) else None
    return {
        "path": str(path), "relative_path": relative, "sha256": digest,
        "size_bytes": len(raw), "format": "JSON", "parse_status": "parsed",
        "top_level_kind": kind, "top_level_item_count": count,
        "error": None, "warnings": [],
    }


def _compact_record(record) -> dict:
    summary = {
        "path": record.path, "relative_path": record.relative_path,
        "sha256": record.sha256, "size_bytes": record.size_bytes,
        "format": record.format, "parse_status": record.parse_status,
        "encoding": record.encoding, "delimiter": record.delimiter,
        "has_header": record.has_header, "row_count": record.row_count,
        "column_count": record.column_count,
        "malformed_row_count": record.malformed_row_count,
        "error": record.error, "warnings": list(record.warnings),
    }
    if record.xml_structure is not None:
        xml = record.xml_structure
        summary["xml"] = {
            "root_tag": xml.root_tag,
            "top_level_child_count": xml.top_level_child_count,
            "element_count": xml.element_count,
            "observed_max_depth": xml.observed_max_depth,
            "unique_element_path_count": xml.unique_element_path_count,
            "repeated_path_count": xml.repeated_path_count,
        }
    return summary


def inspect_declared_sources(project_root: str | Path, mode: str,
                             raw_paths: str) -> list[dict]:
    """Inspect files allowed by the selected mode without changing that mode."""
    from ml_lab.data import inspect_file

    root = Path(project_root).expanduser().resolve()
    selected = _paths_for_mode(root, mode, raw_paths)
    results = []
    for path, relative in selected:
        if mode == "native_hierarchical" and path.suffix.casefold() == ".json":
            results.append(_json_summary(path, relative))
        else:
            record = inspect_file(path, root=root, preview_rows=10)
            results.append(_compact_record(record))
    return results


def _ensure_table(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS mlwb_intake_draft (
        instance_id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        sources_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""")


def save_intake_draft(project_root: str | Path, instance_id: str,
                      mode: str, sources: list[dict]) -> dict:
    store = ExperimentStore(Path(project_root))
    updated_at = datetime.now(timezone.utc).isoformat()
    encoded = json.dumps(sources, ensure_ascii=False, separators=(",", ":"))
    with store._connection(write=True) as db:
        _ensure_table(db)
        db.execute("""INSERT INTO mlwb_intake_draft(instance_id, mode, sources_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET
            mode=excluded.mode, sources_json=excluded.sources_json,
            updated_at=excluded.updated_at""",
            (instance_id, mode, encoded, updated_at))
    return {"mode": mode, "sources": sources, "updated_at": updated_at}


def get_intake_draft(project_root: str | Path, instance_id: str) -> dict | None:
    store = ExperimentStore(Path(project_root))
    try:
        with store._connection() as db:
            row = db.execute(
                "SELECT mode, sources_json, updated_at FROM mlwb_intake_draft WHERE instance_id=?",
                (instance_id,),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).casefold():
            return None
        raise
    if row is None:
        return None
    try:
        sources = json.loads(row["sources_json"])
    except (TypeError, ValueError):
        return None
    if not isinstance(sources, list) or any(not isinstance(item, dict) for item in sources):
        return None
    return {"mode": row["mode"], "sources": sources, "updated_at": row["updated_at"]}


def verify_intake_draft(project_root: str | Path, draft: dict) -> None:
    """Reject stale or escaped paths before presenting stored review details."""
    root = Path(project_root).expanduser().resolve()
    sources = draft.get("sources", [])
    raw_paths = "\n".join(item.get("path", "") for item in sources if isinstance(item, dict))
    selected_sources = _paths_for_mode(root, draft.get("mode", ""), raw_paths)
    for item, (selected, relative) in zip(sources, selected_sources):
        if _sha256(selected) != item.get("sha256"):
            raise ValueError(
                f"Source changed after inspection: {selected}. Inspect it again to refresh the review."
            )


def existing_dataset_sources(project_root: str | Path, context: dict,
                             mode: str) -> list[dict]:
    """Return reusable local table paths on explicit user request only."""
    from ml_lab.experiments import ExperimentStore
    from ml_lab.experiments.workbench_preflight import inspect_existing_work

    if mode not in _TABULAR_MODES and mode != "related_files":
        return []
    result = inspect_existing_work(ExperimentStore(Path(project_root)), context)
    candidates: list[dict] = []
    seen: set[str] = set()

    def append(path: str, label: str, status: str, detail: str = "") -> None:
        candidate = Path(path)
        if candidate.is_absolute() or ".." in candidate.parts or candidate.suffix.casefold() not in {".csv", ".tsv"}:
            return
        relative = candidate.as_posix()
        if relative in seen:
            return
        seen.add(relative)
        candidates.append({"path": relative, "label": label, "status": status, "detail": detail})

    active = result.get("active")
    if isinstance(active, dict) and active.get("path"):
        append(active["path"], "Currently active dataset", "ready",
               f"{active.get('rows', '?')} rows · {active.get('columns', '?')} columns")
    for item in result.get("saved", []):
        if item.get("status") in {"ready", "found"}:
            append(item.get("path", ""), item.get("name") or "Saved dataset",
                   item["status"], item.get("reason") or "Saved workbench source")
    for item in result.get("derived", []):
        append(item.get("path", ""), "Derived dataset", item.get("status", "found"),
               item.get("reason") or "Verify during source inspection")
    return candidates
