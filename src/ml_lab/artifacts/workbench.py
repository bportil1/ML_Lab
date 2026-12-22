"""Project-local file checkpoints and explicit operation bindings for ML_Lab.

Selection is a reference. Checkpoints are immutable copies with digest checks.
Neither selection nor checkpoint creation changes the active dataset.
"""
from __future__ import annotations

import hashlib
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
            sha256 TEXT NOT NULL, label TEXT NOT NULL, created_at TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS mlwb_file_context (
            instance_id TEXT PRIMARY KEY, selected_path TEXT, selected_sha TEXT,
            selected_checkpoint TEXT, input_path TEXT, input_sha TEXT, input_checkpoint TEXT)""")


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
            "SELECT * FROM mlwb_checkpoints ORDER BY created_at DESC, id")]
    return {"selection": dict(row) if row else {}, "checkpoints": checkpoints}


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
                db.execute("INSERT INTO mlwb_checkpoints VALUES (?,?,?,?,?,?)",
                    (uuid4().hex, selected.get("selected_checkpoint"), destination.relative_to(root).as_posix(),
                     digest, str(label or source.name)[:200], _utcnow()))
    elif action == "unbind":
        with store._connection(write=True) as db:
            db.execute("""UPDATE mlwb_file_context SET input_path=NULL,input_sha=NULL,input_checkpoint=NULL
                WHERE instance_id=?""", (instance_id,))
    else:
        raise ValueError("Unknown workbench action.")
    return state(root, instance_id)


def transform_input(project_root, instance_id):
    selected = state(project_root, instance_id)["selection"]
    if not selected.get("input_path"):
        raise ValueError("No transform input is bound.")
    _, path, _ = _verified(_root(project_root), selected["input_path"], selected["input_sha"])
    return path
