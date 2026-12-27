"""Project-local file checkpoints and explicit operation bindings for ML_Lab.

Selection is a reference. User-created checkpoints are immutable copies with
digest checks. Transform outputs are digest-bound operation references, so
their content is revalidated whenever a checkpoint is selected. Neither
selection nor history recording changes the active dataset or operation input.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from ml_lab.experiments import ExperimentStore
from .discovery import _root, _project_file, _file_digest


def _initialize(store):
    with store._connection(write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS mlwb_checkpoints (
            id TEXT PRIMARY KEY, parent_id TEXT, path TEXT NOT NULL,
            sha256 TEXT NOT NULL, label TEXT NOT NULL, created_at TEXT NOT NULL,
            operation_kind TEXT NOT NULL DEFAULT 'checkpoint', operation_json TEXT,
            input_path TEXT, input_sha TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS mlwb_file_context (
            instance_id TEXT PRIMARY KEY, selected_path TEXT, selected_sha TEXT,
            selected_checkpoint TEXT, input_path TEXT, input_sha TEXT, input_checkpoint TEXT)""")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(mlwb_checkpoints)")}
        additions = {
            "operation_kind": "TEXT NOT NULL DEFAULT 'checkpoint'",
            "operation_json": "TEXT",
            "input_path": "TEXT",
            "input_sha": "TEXT",
        }
        for name, declaration in additions.items():
            if name not in columns:
                db.execute(f"ALTER TABLE mlwb_checkpoints ADD COLUMN {name} {declaration}")


def _relative(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Choose a project file.")
    path = Path(value).expanduser()
    if path.is_absolute():
        path = path.relative_to(root)
    relative = path.as_posix()
    candidate = _project_file(root, relative)
    if not candidate.is_file():
        raise ValueError("Selected file is unavailable.")
    return relative, candidate


def _verified(root, path, expected=None):
    relative, candidate = _relative(root, path)
    _, digest = _file_digest(candidate)
    if expected is not None and digest != expected:
        raise ValueError("File changed since selection. Select it again explicitly.")
    return relative, candidate, digest


def state(project_root, instance_id):
    root = _root(project_root)
    store = ExperimentStore(root)
    _initialize(store)
    with store._connection() as db:
        row = db.execute("SELECT * FROM mlwb_file_context WHERE instance_id=?", (instance_id,)).fetchone()
        checkpoints = [dict(r) for r in db.execute(
            "SELECT * FROM mlwb_checkpoints ORDER BY created_at, id")]
    by_id = {item["id"]: item for item in checkpoints}
    children = {item["id"]: [] for item in checkpoints}
    for item in checkpoints:
        if item.get("parent_id") in children:
            children[item["parent_id"]].append(item["id"])

    def lineage(checkpoint_id):
        chain, seen = [], set()
        current = by_id.get(checkpoint_id)
        while current is not None and current["id"] not in seen:
            seen.add(current["id"])
            chain.append(current)
            current = by_id.get(current.get("parent_id"))
        chain.reverse()
        return chain

    branches = []
    for item in checkpoints:
        if children[item["id"]]:
            continue
        chain = lineage(item["id"])
        branches.append({
            "tip_id": item["id"],
            "label": " → ".join(node["label"] for node in chain),
            "checkpoint_ids": [node["id"] for node in chain],
        })
    selection = dict(row) if row else {}
    selected_checkpoint = selection.get("selected_checkpoint")
    selected_history = lineage(selected_checkpoint) if selected_checkpoint else []
    selected_branch = next((branch["tip_id"] for branch in branches
                            if selected_checkpoint == branch["tip_id"]), None)
    return {"selection": selection, "checkpoints": checkpoints,
            "branches": branches, "history": selected_history,
            "selected_branch": selected_branch}


def update(project_root, instance_id, action, *, path=None, checkpoint_id=None, label=None):
    root = _root(project_root)
    store = ExperimentStore(root)
    _initialize(store)
    if action == "select":
        if checkpoint_id:
            with store._connection() as db:
                checkpoint = db.execute("SELECT * FROM mlwb_checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
            if checkpoint is None:
                raise ValueError("Unknown checkpoint.")
            relative, _, digest = _verified(root, checkpoint["path"], checkpoint["sha256"])
        else:
            relative, _, digest = _verified(root, path)
        with store._connection(write=True) as db:
            db.execute("""INSERT INTO mlwb_file_context(instance_id,selected_path,selected_sha,selected_checkpoint)
                VALUES (?,?,?,?) ON CONFLICT(instance_id) DO UPDATE SET
                selected_path=excluded.selected_path, selected_sha=excluded.selected_sha,
                selected_checkpoint=excluded.selected_checkpoint""",
                (instance_id, relative, digest, checkpoint_id or None))
    elif action == "select_branch":
        if not checkpoint_id:
            raise ValueError("Choose a checkpoint branch.")
        return update(root, instance_id, "select", checkpoint_id=checkpoint_id)
    elif action == "clear":
        with store._connection(write=True) as db:
            db.execute("""UPDATE mlwb_file_context SET selected_path=NULL,selected_sha=NULL,
                selected_checkpoint=NULL WHERE instance_id=?""", (instance_id,))
    elif action in ("checkpoint", "bind"):
        selected = state(root, instance_id)["selection"]
        if not selected.get("selected_path"):
            raise ValueError("Select a file first.")
        relative, source, digest = _verified(root, selected["selected_path"], selected["selected_sha"])
        if action == "bind":
            if source.suffix.lower() not in (".csv", ".tsv"):
                raise ValueError("Transform input must be a CSV or TSV file.")
            with store._connection(write=True) as db:
                db.execute("""UPDATE mlwb_file_context SET input_path=?,input_sha=?,input_checkpoint=?
                    WHERE instance_id=?""", (relative, digest, selected.get("selected_checkpoint"), instance_id))
        else:
            # Content-addressed storage. Publish only a fully copied, verified file.
            # Validate the directory components using a file member path.
            # _project_file requires an existing leaf to be a regular file.
            directory = _project_file(root, "artifacts/ml_lab_workbench/checkpoints/.directory-check").parent
            directory.mkdir(parents=True, exist_ok=True)
            destination = _project_file(root, "artifacts/ml_lab_workbench/checkpoints/" + digest + source.suffix.lower())
            fd, temp = tempfile.mkstemp(dir=directory)
            try:
                with os.fdopen(fd, "wb") as out, source.open("rb") as inp:
                    shutil.copyfileobj(inp, out)
                    out.flush()
                    os.fsync(out.fileno())
                if _file_digest(Path(temp))[1] != digest:
                    raise ValueError("Source changed while checkpoint was being copied.")
                try:
                    os.link(temp, destination)
                except FileExistsError:
                    if _file_digest(destination)[1] != digest:
                        raise ValueError("Existing checkpoint content failed verification.")
            finally:
                os.unlink(temp)
            from ml_lab.experiments.store import _utcnow
            with store._connection(write=True) as db:
                db.execute("""INSERT INTO mlwb_checkpoints
                    (id,parent_id,path,sha256,label,created_at,operation_kind,operation_json,input_path,input_sha)
                    VALUES (?,?,?,?,?,?,'checkpoint',NULL,NULL,NULL)""",
                    (uuid4().hex, selected.get("selected_checkpoint"), destination.relative_to(root).as_posix(),
                     digest, str(label or source.name)[:200], _utcnow()))
    elif action == "unbind":
        with store._connection(write=True) as db:
            db.execute("""UPDATE mlwb_file_context SET input_path=NULL,input_sha=NULL,input_checkpoint=NULL
                WHERE instance_id=?""", (instance_id,))
    else:
        raise ValueError("Unknown workbench action.")
    return state(root, instance_id)


def record_transform_result(project_root, instance_id, *, input_path, output_path,
                            recipe, operations, summary, manifest_path=None):
    """Record a successful tabular transformation as a branchable output reference.

    The output is bound to its digest and remains at its materialized path. No
    extra matrix copy is made. If the output changes later, checkpoint
    selection detects the changed digest instead of silently accepting it.
    """
    root = _root(project_root)
    store = ExperimentStore(root)
    _initialize(store)
    output_relative, _, output_sha = _verified(root, str(output_path))
    source_file = Path(input_path).expanduser().resolve()
    if not source_file.is_file():
        raise ValueError("Transformation input is unavailable for workbench history.")
    input_sha = _file_digest(source_file)[1]
    try:
        input_relative, _, _ = _verified(root, str(source_file))
    except ValueError:
        input_relative = source_file.as_posix()

    current = state(root, instance_id)["selection"]
    parent_id = None
    if (current.get("selected_path") == input_relative and current.get("selected_sha") == input_sha):
        parent_id = current.get("selected_checkpoint")
    if (parent_id is None and current.get("input_path") == input_relative
            and current.get("input_sha") == input_sha):
        parent_id = current.get("input_checkpoint")

    name = recipe.get("name") if isinstance(recipe, dict) else None
    visible_operations = []
    for item in operations if isinstance(operations, list) else []:
        if not isinstance(item, dict):
            continue
        visible_operations.append({
            "type": str(item.get("type") or "Transformation"),
            "affected_rows": item.get("affected_rows"),
            "coercion_failures": item.get("coercion_failures"),
        })
    details = {
        "recipe_name": str(name or "Tabular transformation")[:200],
        "operations": visible_operations,
        "summary": summary if isinstance(summary, dict) else {},
        "manifest_path": str(manifest_path) if manifest_path else None,
    }
    output_label = Path(output_relative).name
    label = f"{details['recipe_name']} · {output_label}"[:200]
    from ml_lab.experiments.store import _utcnow
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO mlwb_checkpoints
            (id,parent_id,path,sha256,label,created_at,operation_kind,operation_json,input_path,input_sha)
            VALUES (?,?,?,?,?,?,'tabular_transform',?,?,?)""",
            (uuid4().hex, parent_id, output_relative, output_sha, label,
             _utcnow(),
             json.dumps(details, ensure_ascii=False, separators=(",", ":")),
             input_relative, input_sha))
    return state(root, instance_id)


def transform_input(project_root, instance_id):
    selected = state(project_root, instance_id)["selection"]
    if not selected.get("input_path"):
        raise ValueError("No transform input is bound.")
    _, path, _ = _verified(_root(project_root), selected["input_path"], selected["input_sha"])
    return path
