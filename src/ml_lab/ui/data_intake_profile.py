"""Explicit per-field summaries for the guided intake workflow."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from pathlib import Path

from ml_lab.experiments import ExperimentStore

from .data_intake_draft import verify_intake_draft


def _structure_fingerprint(structure: dict) -> str:
    payload = json.dumps(structure, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_intake_profile(project_root: str | Path, mode: str, draft: dict,
                         structure: dict) -> dict:
    """Profile table fields without pairwise analysis or source mutation."""
    from ml_lab.data import profile_file

    root = Path(project_root).expanduser().resolve()
    verify_intake_draft(root, draft)
    if draft.get("mode") != mode or structure.get("mode") != mode:
        raise ValueError("The selected data path changed. Reopen structure setup.")
    draft_sources = draft.get("sources", [])
    structure_sources = structure.get("sources", [])
    if len(draft_sources) != len(structure_sources):
        raise ValueError("Source selection changed. Reopen structure setup.")
    for source, selected in zip(draft_sources, structure_sources):
        if (source.get("relative_path") != selected.get("relative_path") or
                source.get("sha256") != selected.get("source_sha256")):
            raise ValueError("Source selection changed. Reopen structure setup.")

    if mode == "related_files":
        mappings = structure.get("relation_mappings", [])
        if not structure.get("primary_source") or len(mappings) != len(structure_sources) - 1:
            raise ValueError("Choose a reference table and save every related-file key mapping first.")

    sources = []
    if mode == "native_hierarchical":
        for selected in structure_sources:
            sources.append({
                "path": selected["path"], "relative_path": selected["relative_path"],
                "source_sha256": selected["source_sha256"],
                "status": "native_structure_reviewed",
                "kind": selected.get("kind"),
                "record_root": selected.get("record_root"),
                "json_scope": selected.get("json_scope"),
                "note": "Tabular field statistics require an explicit extraction or field-binding step.",
            })
        return {
            "schema": "ml-lab.guided-intake-profile@1", "mode": mode,
            "status": "native_structure_reviewed", "sources": sources,
            "note": "Native hierarchical data remains in its selected source structure. No rows or fields were inferred.",
        }

    for selected in structure_sources:
        if selected.get("kind") != "table":
            raise ValueError(f"Tabular field profile is unavailable for {selected.get('relative_path', 'source')}.")
        profile = profile_file(
            selected["path"], root=root,
            header_mode=selected.get("header_mode", "auto"),
            relationship_rows=0, max_relationship_pairs=0,
        )
        if profile.source_sha256 != selected["source_sha256"]:
            raise ValueError(f"Source changed during field profiling: {selected['relative_path']}")
        fields = [{
            "name": column.name, "position": column.position,
            "inferred_type": column.inferred_type,
            "non_missing_count": column.non_missing_count,
            "missing_count": column.missing_count,
            "missing_rate": column.missing_rate,
            "unique_count": column.unique_count,
            "constant": column.constant,
            "likely_identifier": column.likely_identifier,
        } for column in profile.columns]
        sources.append({
            "path": selected["path"], "relative_path": selected["relative_path"],
            "source_sha256": selected["source_sha256"],
            "status": "profiled", "header_mode": selected.get("header_mode"),
            "source_row_count": profile.source_row_count,
            "profiled_row_count": profile.profiled_row_count,
            "column_count": profile.column_count,
            "sampled": profile.sampled,
            "duplicate_row_count": profile.duplicate_row_count,
            "fields": fields, "warnings": list(profile.warnings),
        })
    return {
        "schema": "ml-lab.guided-intake-profile@1", "mode": mode,
        "status": "profiled", "sources": sources,
        "pairwise_relationships_computed": False,
    }


def _ensure_table(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS mlwb_intake_profile (
        instance_id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        structure_sha256 TEXT NOT NULL,
        profile_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""")


def save_intake_profile(project_root: str | Path, instance_id: str,
                        profile: dict, structure: dict) -> dict:
    store = ExperimentStore(Path(project_root))
    updated_at = datetime.now(timezone.utc).isoformat()
    structure_sha256 = _structure_fingerprint(structure)
    encoded = json.dumps(profile, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with store._connection(write=True) as db:
        _ensure_table(db)
        db.execute("""INSERT INTO mlwb_intake_profile(instance_id, mode, structure_sha256,
            profile_json, updated_at) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET mode=excluded.mode,
            structure_sha256=excluded.structure_sha256,
            profile_json=excluded.profile_json, updated_at=excluded.updated_at""",
            (instance_id, profile["mode"], structure_sha256, encoded, updated_at))
    return {"mode": profile["mode"], "structure_sha256": structure_sha256,
            "profile": profile, "updated_at": updated_at}


def get_intake_profile(project_root: str | Path, instance_id: str) -> dict | None:
    store = ExperimentStore(Path(project_root))
    try:
        with store._connection() as db:
            row = db.execute("SELECT mode, structure_sha256, profile_json, updated_at "
                             "FROM mlwb_intake_profile WHERE instance_id=?",
                             (instance_id,)).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).casefold():
            return None
        raise
    if row is None:
        return None
    try:
        profile = json.loads(row["profile_json"])
    except (TypeError, ValueError):
        return None
    if not isinstance(profile, dict):
        return None
    return {"mode": row["mode"], "structure_sha256": row["structure_sha256"],
            "profile": profile, "updated_at": row["updated_at"]}


def verify_intake_profile(structure: dict, saved: dict | None, mode: str) -> dict | None:
    if not saved or saved.get("mode") != mode:
        return None
    if saved.get("structure_sha256") != _structure_fingerprint(structure):
        return None
    profile = saved.get("profile")
    if not isinstance(profile, dict) or profile.get("mode") != mode:
        return None
    return profile
