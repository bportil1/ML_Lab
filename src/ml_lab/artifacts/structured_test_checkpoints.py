"""STN-12: immutable source-bound network recipes in the ML Lab workbench.

A checkpoint stores a compact recipe and a digest of the computed network.
Opening replays against the exact source revision. It never copies source rows
or changes the active dataset, selected file, or transformation input.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from ml_lab.data.matrix_owner import resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index, _binding, _digest
from ml_lab.data.structured_test_network import build_dataset_test_network, _network_rules
from .contracts import ArtifactFile, ArtifactVerification, InternalArtifactDescriptor
from .discovery import ArtifactDiscoveryError, DiscoveredArtifact, _root, _project_file, _json_document

SCHEMA = "ml-lab.structured-test-network-checkpoint@1"
DIRECTORY = "artifacts/structured_test_network"
KIND = "structured_test_network"


def _relative(root, path):
    path = Path(path).absolute()
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ArtifactDiscoveryError("Checkpoint sources must be inside the current project") from exc
    if _project_file(root, relative) != path or not path.is_file():
        raise ArtifactDiscoveryError("Checkpoint source is unavailable or unsafe")
    return relative


def _network_digest(network):
    # Avoid constructing a second full serialized copy of a large graph.
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    for chunk in encoder.iterencode([network.nodes, network.edges, network.components]):
        digest.update(chunk.encode("ascii"))
    return "sha256:" + digest.hexdigest()


def _validate(doc):
    fields = {"schema", "checkpoint_id", "parent", "label", "source_path", "source",
              "collection_manifest", "header_mode", "column_id", "rules", "graph_id",
              "network_digest", "summary"}
    if not isinstance(doc, dict) or set(doc) != fields or doc["schema"] != SCHEMA:
        raise ArtifactDiscoveryError("Invalid structured test checkpoint")
    from .contracts import _relative_path
    _relative_path(doc["source_path"])
    if doc["collection_manifest"] is not None:
        _relative_path(doc["collection_manifest"])
    if (not isinstance(doc["checkpoint_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", doc["checkpoint_id"])
            or not isinstance(doc["label"], str) or not doc["label"] or len(doc["label"]) > 200
            or doc["header_mode"] not in ("auto", "present", "absent")
            or not isinstance(doc["column_id"], str) or not doc["column_id"]
            or not isinstance(doc["source"], dict) or doc["source"].get("owner") != "ml_lab"
            or not isinstance(doc["summary"], dict)
            or not isinstance(doc["network_digest"], str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", doc["network_digest"])):
        raise ArtifactDiscoveryError("Invalid checkpoint fields")
    parent = doc["parent"]
    if parent is not None and (not isinstance(parent, dict) or set(parent) != {"id", "sha256"}
            or not isinstance(parent["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", parent["id"])
            or parent["id"] == doc["checkpoint_id"] or not isinstance(parent["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", parent["sha256"])):
        raise ArtifactDiscoveryError("Invalid checkpoint parent")
    rules = _network_rules(doc["rules"])
    expected = "test-network:" + _digest([_binding(doc["source"]), doc["column_id"], rules])
    if rules != doc["rules"] or doc["graph_id"] != expected:
        raise ArtifactDiscoveryError("Checkpoint graph binding does not match its configuration")


def inspect_test_checkpoint(project_root, relative):
    root = _root(project_root)
    if not isinstance(relative, str) or not re.fullmatch(
            DIRECTORY + r"/[0-9a-f]{64}\.stn\.json", relative):
        raise ArtifactDiscoveryError("Unsupported test checkpoint path")
    doc, size, digest = _json_document(root, relative)
    try:
        _validate(doc)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ArtifactDiscoveryError("Invalid checkpoint fields") from exc
    expected = Path(relative).name.split(".")[0]
    status = "verified" if digest == expected else "changed"
    descriptor = InternalArtifactDescriptor("analysis_result", SCHEMA, relative,
        (ArtifactFile("report", relative, expected, size),), "result_only", "descriptive")
    item = DiscoveredArtifact(descriptor, ArtifactVerification(descriptor.artifact_id, status,
        (relative,) if status == "verified" else (),
        problems=() if status == "verified" else ("Checkpoint content hash changed.",)), KIND)
    return item, doc


def _checkpoint_record(root, checkpoint_id):
    from .workbench import _initialize, _verified
    from ml_lab.experiments import ExperimentStore
    if not isinstance(checkpoint_id, str) or not re.fullmatch(r"[0-9a-f]{32}", checkpoint_id):
        raise ArtifactDiscoveryError("Invalid checkpoint ID")
    store = ExperimentStore(root)
    _initialize(store)
    with store._connection() as db:
        row = db.execute("SELECT * FROM mlwb_checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
    if row is None or row["operation_kind"] != KIND:
        raise ArtifactDiscoveryError("Unknown structured test checkpoint")
    relative, _, digest = _verified(root, row["path"], row["sha256"])
    item, doc = inspect_test_checkpoint(root, relative)
    if (item.verification.status != "verified" or doc["checkpoint_id"] != checkpoint_id or
            (doc["parent"]["id"] if doc["parent"] else None) != row["parent_id"]):
        raise ArtifactDiscoveryError("Checkpoint identity changed")
    if doc["parent"]:
        with store._connection() as db:
            parent = db.execute("SELECT path,sha256,operation_kind FROM mlwb_checkpoints WHERE id=?",
                                (doc["parent"]["id"],)).fetchone()
        if parent is None or parent["operation_kind"] != KIND or parent["sha256"] != doc["parent"]["sha256"]:
            raise ArtifactDiscoveryError("Parent checkpoint is unavailable or changed")
        _verified(root, parent["path"], parent["sha256"])
    return dict(row), doc, digest


def list_test_checkpoints(project_root, source, column_id):
    from .workbench import _initialize
    from ml_lab.experiments import ExperimentStore
    root = _root(project_root)
    store = ExperimentStore(root)
    _initialize(store)
    with store._connection() as db:
        rows = list(db.execute("SELECT id,parent_id,label,created_at FROM mlwb_checkpoints "
                               "WHERE operation_kind=? ORDER BY created_at,id", (KIND,)))
    records = []
    for row in rows:
        try:
            _, doc, _ = _checkpoint_record(root, row["id"])
            if doc["source"] == source and doc["column_id"] == column_id:
                records.append({"id": row["id"], "parent_id": row["parent_id"],
                    "label": row["label"], "created_at": row["created_at"],
                    "graph_id": doc["graph_id"], "rules": doc["rules"]})
        except (ValueError, OSError):
            continue  # Unverified checkpoints cannot be opened or used as parents.
    return records


def _source_snapshot(root, path, source, header_mode, collection_manifest):
    relative = _relative(root, path)
    manifest = _relative(root, collection_manifest) if collection_manifest is not None else None
    snapshot = resolve_matrix_source(path, expected_source=source, header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    return relative, manifest, snapshot


def _write(root, doc):
    raw = json.dumps(doc, sort_keys=True, ensure_ascii=True, allow_nan=False,
                     separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256(raw).hexdigest()
    relative = DIRECTORY + "/" + digest + ".stn.json"
    path = _project_file(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _project_file(root, relative)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(temporary)
    item, _ = inspect_test_checkpoint(root, relative)
    if item.verification.status != "verified":
        raise ArtifactDiscoveryError("Existing checkpoint failed verification")
    return relative, digest


def publish_test_checkpoint(project_root, path, *, source, column_id, rules,
                            parent_id=None, label=None, header_mode="auto", collection_manifest=None):
    """Explicitly save a verified recipe and append a branchable workbench node."""
    from .workbench import _initialize
    from ml_lab.experiments import ExperimentStore
    from ml_lab.experiments.store import _utcnow
    root = _root(project_root)
    relative, manifest, snapshot = _source_snapshot(root, path, source, header_mode, collection_manifest)
    rules = _network_rules(rules)
    index = build_test_index(snapshot, column_id)
    network = build_dataset_test_network(index, rules)
    parent = None
    if parent_id is not None:
        _, previous, digest = _checkpoint_record(root, parent_id)
        if (previous["source"] != source or previous["source_path"] != relative or
                previous["column_id"] != column_id or previous["collection_manifest"] != manifest):
            raise ArtifactDiscoveryError("Parent checkpoint belongs to another source or column")
        parent = {"id": parent_id, "sha256": digest}
    if label is not None and (not isinstance(label, str) or not label.strip() or len(label.strip()) > 200):
        raise ArtifactDiscoveryError("Checkpoint label must contain 1–200 characters")
    checkpoint_id = uuid4().hex
    doc = {"schema": SCHEMA, "checkpoint_id": checkpoint_id, "parent": parent,
           "label": label.strip() if label else "Structured test network",
           "source_path": relative, "source": source, "collection_manifest": manifest,
           "header_mode": header_mode, "column_id": column_id, "rules": rules,
           "graph_id": network.graph_id, "network_digest": _network_digest(network),
           "summary": network.summary()}
    _validate(doc)
    # Recheck the source before publishing a checkpoint of the computation.
    resolve_matrix_source(path, expected_source=source, header_mode=header_mode,
                          collection_manifest=collection_manifest)
    artifact_path, digest = _write(root, doc)
    store = ExperimentStore(root)
    _initialize(store)
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO mlwb_checkpoints
            (id,parent_id,path,sha256,label,created_at,operation_kind,operation_json,input_path,input_sha)
            VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (checkpoint_id, parent_id, artifact_path, digest, doc["label"], _utcnow(), KIND,
             json.dumps({"column_id": column_id, "rules": rules, "graph_id": network.graph_id},
                        sort_keys=True, separators=(",", ":")), relative, source["file_sha256"]))
    return {"id": checkpoint_id, "parent_id": parent_id, "path": artifact_path,
            "label": doc["label"], "graph_id": network.graph_id}


def restore_test_checkpoint(project_root, checkpoint_id, *, expected_source=None, expected_column=None):
    root = _root(project_root)
    _, doc, _ = _checkpoint_record(root, checkpoint_id)
    if ((expected_source is not None and doc["source"] != expected_source) or
            (expected_column is not None and doc["column_id"] != expected_column)):
        raise ArtifactDiscoveryError("Checkpoint belongs to another source or column")
    path = _project_file(root, doc["source_path"])
    manifest = _project_file(root, doc["collection_manifest"]) if doc["collection_manifest"] else None
    snapshot = resolve_matrix_source(path, expected_source=doc["source"], header_mode=doc["header_mode"],
                                     collection_manifest=manifest)
    network = build_dataset_test_network(build_test_index(snapshot, doc["column_id"]), doc["rules"])
    if network.graph_id != doc["graph_id"] or _network_digest(network) != doc["network_digest"]:
        raise ArtifactDiscoveryError("Checkpoint replay differs from the recorded network")
    return doc
