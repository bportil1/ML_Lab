"""Explicit, mode-specific structure choices for the guided intake flow."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

from ml_lab.experiments import ExperimentStore

from .data_intake_draft import verify_intake_draft


def inspect_structure_options(project_root: str | Path, draft: dict) -> list[dict]:
    """Build current structural choices from the exact reviewed source bytes."""
    from ml_lab.data import inspect_file

    root = Path(project_root).expanduser().resolve()
    verify_intake_draft(root, draft)
    options = []
    for index, source in enumerate(draft.get("sources", [])):
        path = Path(source["path"])
        item = {
            "index": index, "path": source["path"],
            "relative_path": source["relative_path"],
            "sha256": source["sha256"], "suffix": path.suffix.casefold(),
            "parse_status": source.get("parse_status", "unknown"),
        }
        if path.suffix.casefold() in {".csv", ".tsv"}:
            record = inspect_file(path, root=root)
            if record.sha256 != source["sha256"]:
                raise ValueError(f"Source changed during structure review: {path}")
            item.update({
                "kind": "table", "header_guess": "present" if record.has_header else "absent",
                "columns": list(record.columns), "row_count": record.row_count,
                "malformed_row_count": record.malformed_row_count,
            })
        elif path.suffix.casefold() == ".xml":
            record = inspect_file(path, root=root)
            if record.sha256 != source["sha256"]:
                raise ValueError(f"Source changed during structure review: {path}")
            structure = record.xml_structure
            candidates = []
            if structure is not None:
                candidates = [{
                    "path": candidate.path,
                    "canonical_path": candidate.canonical_path,
                    "occurrence_count": candidate.occurrence_count,
                    "depth": candidate.depth,
                    "score": candidate.score,
                    "reasons": list(candidate.reasons),
                } for candidate in structure.record_candidates]
            item.update({
                "kind": "xml", "xml_root": structure.root_tag if structure else None,
                "record_candidates": candidates,
            })
        elif path.suffix.casefold() == ".json":
            item.update({
                "kind": "json", "top_level_kind": source.get("top_level_kind"),
                "top_level_item_count": source.get("top_level_item_count"),
            })
        else:
            raise ValueError(f"Unsupported source in structure review: {path}")
        options.append(item)
    return options


def select_intake_structure(project_root: str | Path, mode: str, draft: dict,
                            submitted: dict) -> dict:
    """Validate explicit header/layout/root choices without materializing rows."""
    from .header_hierarchy import header_topology

    options = inspect_structure_options(project_root, draft)
    if draft.get("mode") != mode:
        raise ValueError("The selected data path changed. Reopen source review before continuing.")
    selected_sources = []
    for option in options:
        index = option["index"]
        selected = {
            "path": option["path"], "relative_path": option["relative_path"],
            "source_sha256": option["sha256"], "kind": option["kind"],
        }
        if option["kind"] == "table":
            header_mode = str(submitted.get(f"header_mode_{index}", ""))
            if header_mode not in {"present", "absent"}:
                raise ValueError(f"Choose whether {option['relative_path']} has a header row.")
            from ml_lab.data import inspect_file
            record = inspect_file(option["path"], root=project_root, header_mode=header_mode)
            if record.sha256 != option["sha256"]:
                raise ValueError(f"Source changed while selecting its header: {option['relative_path']}")
            selected.update({
                "header_mode": header_mode, "columns": list(record.columns),
                "row_count": record.row_count,
                "malformed_row_count": record.malformed_row_count,
            })
            if mode == "header_hierarchy":
                layout = str(submitted.get("header_layout", ""))
                if layout not in {"flat", "slash_paths"}:
                    raise ValueError("Choose flat columns or slash-delimited column hierarchy.")
                if layout == "slash_paths" and header_mode != "present":
                    raise ValueError("Slash-delimited hierarchy requires a header row.")
                if layout == "slash_paths":
                    nodes, _, _, _, warnings = header_topology(
                        record.columns, table_name=Path(option["path"]).name,
                        policy="paths:/",
                    )
                    paths = [node.get("attributes", {}).get("path_segments", [node["label"]])
                             for node in nodes if node.get("kind") in {"header_path", "column"}]
                else:
                    warnings, paths = [], [[name] for name in record.columns]
                selected.update({"layout": layout, "column_paths": paths,
                                 "warnings": list(warnings)})
            else:
                selected["layout"] = "flat"
                selected["column_paths"] = [[name] for name in record.columns]
                selected["warnings"] = []
        elif option["kind"] == "xml":
            root_path = str(submitted.get(f"record_root_{index}", ""))
            allowed = {item["canonical_path"] for item in option["record_candidates"]}
            if root_path and root_path not in allowed:
                raise ValueError(f"Choose a record root listed for {option['relative_path']}.")
            selected["record_root"] = root_path or None
            selected["record_root_candidates"] = option["record_candidates"]
        elif option["kind"] == "json":
            choice = str(submitted.get(f"json_scope_{index}", ""))
            if choice != "whole_document":
                raise ValueError(f"Keep the complete JSON document selected for {option['relative_path']}.")
            selected["json_scope"] = "whole_document"
        selected_sources.append(selected)
    return {
        "schema": "ml-lab.guided-intake-structure@1",
        "mode": mode,
        "sources": selected_sources,
    }


def choose_relation_primary(structure: dict, primary_source: str) -> dict:
    """Set the explicit reference table for a related-files workflow."""
    if structure.get("mode") != "related_files":
        raise ValueError("Primary-table selection is available only for related files.")
    paths = {item.get("relative_path") for item in structure.get("sources", [])}
    if primary_source not in paths:
        raise ValueError("Choose a primary table from the reviewed source list.")
    updated = dict(structure)
    if structure.get("primary_source") == primary_source:
        return updated
    updated["primary_source"] = primary_source
    updated["relation_mappings"] = []
    return updated


def select_relation_keys(structure: dict, submitted: dict) -> dict:
    """Record one explicitly selected direct key pair per related file."""
    if structure.get("mode") != "related_files":
        raise ValueError("Join-key selection is available only for related files.")
    sources = structure.get("sources", [])
    primary_path = structure.get("primary_source")
    primary = next((item for item in sources if item.get("relative_path") == primary_path), None)
    if primary is None:
        raise ValueError("Choose a primary table before selecting join keys.")
    primary_columns = set(primary.get("columns", []))
    mappings = []
    for index, source in enumerate(sources):
        if source.get("relative_path") == primary_path:
            continue
        primary_key = str(submitted.get(f"primary_key_{index}", ""))
        source_key = str(submitted.get(f"source_key_{index}", ""))
        source_columns = set(source.get("columns", []))
        if primary_key not in primary_columns:
            raise ValueError(f"Choose a key column from the primary table for {source['relative_path']}.")
        if source_key not in source_columns:
            raise ValueError(f"Choose a key column from {source['relative_path']}.")
        mappings.append({
            "source_path": source["relative_path"],
            "primary_key": primary_key,
            "source_key": source_key,
        })
    if len(mappings) != len(sources) - 1:
        raise ValueError("Select a key mapping for every non-primary source.")
    updated = dict(structure)
    updated["relation_mappings"] = mappings
    return updated


def _ensure_table(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS mlwb_intake_structure (
        instance_id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        structure_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""")


def save_intake_structure(project_root: str | Path, instance_id: str,
                          structure: dict) -> dict:
    store = ExperimentStore(Path(project_root))
    updated_at = datetime.now(timezone.utc).isoformat()
    encoded = json.dumps(structure, ensure_ascii=False, separators=(",", ":"))
    with store._connection(write=True) as db:
        _ensure_table(db)
        db.execute("""INSERT INTO mlwb_intake_structure(instance_id, mode, structure_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET
            mode=excluded.mode, structure_json=excluded.structure_json,
            updated_at=excluded.updated_at""",
            (instance_id, structure["mode"], encoded, updated_at))
    return {"structure": structure, "updated_at": updated_at}


def get_intake_structure(project_root: str | Path, instance_id: str) -> dict | None:
    store = ExperimentStore(Path(project_root))
    try:
        with store._connection() as db:
            row = db.execute(
                "SELECT mode, structure_json, updated_at FROM mlwb_intake_structure WHERE instance_id=?",
                (instance_id,),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).casefold():
            return None
        raise
    if row is None:
        return None
    try:
        structure = json.loads(row["structure_json"])
    except (TypeError, ValueError):
        return None
    if not isinstance(structure, dict) or not isinstance(structure.get("sources"), list):
        return None
    return {"mode": row["mode"], "structure": structure, "updated_at": row["updated_at"]}


def verify_intake_structure(draft: dict, saved: dict | None, mode: str) -> dict | None:
    """Discard choices whenever mode or pinned source identities have changed."""
    if not saved or saved.get("mode") != mode:
        return None
    structure = saved.get("structure")
    if not isinstance(structure, dict) or structure.get("mode") != mode:
        return None
    draft_sources = draft.get("sources", [])
    structure_sources = structure.get("sources", [])
    if len(draft_sources) != len(structure_sources):
        return None
    if any(left.get("relative_path") != right.get("relative_path") or
           left.get("sha256") != right.get("source_sha256")
           for left, right in zip(draft_sources, structure_sources)):
        return None
    return structure
