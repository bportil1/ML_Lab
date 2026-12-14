"""IAW-02: read-only discovery and verification of existing ML_Lab artifacts.

The producer manifest / immutable snapshot / existing experiment registry remains
its own authority. This module creates *no* catalogs, databases, provenance
records, exports or source mappings; it never treats external files as internal
outputs or XML structure as aligned observations.
"""
from __future__ import annotations

import csv
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Any
from urllib.parse import quote

from .contracts import ArtifactContractError, ArtifactFile, ArtifactVerification, InternalArtifactDescriptor

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_COLLECTION_SCHEMA = "ml-lab.xml-collection-materialization@1"
_PREVIEW_SCHEMA = "ml-lab.xml-typed-preview-snapshot@1"
_RECORD_SCHEMA = "ml-lab.xml-typed-materialization@1"
_SCAN_ROOTS = ("analysis", "artifacts", "data", "outputs")


class ArtifactDiscoveryError(ValueError):
    """A requested artifact path or project boundary is invalid."""


class ArtifactUnsupportedError(ArtifactDiscoveryError):
    """A recognized producer path has a version not supported by IAW-02."""


@dataclass(frozen=True, slots=True)
class DiscoveredArtifact:
    descriptor: InternalArtifactDescriptor
    verification: ArtifactVerification
    authority: str

    def to_dict(self) -> dict[str, Any]:
        return {"descriptor": self.descriptor.to_dict(),
                "verification": self.verification.to_dict(), "authority": self.authority}


@dataclass(frozen=True, slots=True)
class DiscoveryIssue:
    path: str
    status: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "status": self.status, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class ArtifactDiscoveryReport:
    artifacts: tuple[DiscoveredArtifact, ...]
    issues: tuple[DiscoveryIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "ml-lab.internal-artifact-discovery@1",
                "artifacts": [item.to_dict() for item in self.artifacts],
                "issues": [issue.to_dict() for issue in self.issues]}


def _root(project_root: str | Path) -> Path:
    project = Path(project_root).expanduser().absolute()
    if project.is_symlink() or not project.is_dir():
        raise ArtifactDiscoveryError("project root must be a real local directory")
    return project.resolve(strict=True)


def _project_file(root: Path, relative: str) -> Path:
    """Require canonical project-relative names and reject *all* symlink parts."""
    from .contracts import _relative_path

    try:
        _relative_path(relative)
    except ArtifactContractError as exc:
        raise ArtifactDiscoveryError(str(exc)) from exc
    candidate = root
    parts = Path(relative).parts
    for index, part in enumerate(parts):
        candidate = candidate / part
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            # A not-yet-created leaf / missing directory is a legitimate
            # missing-member result, never an invitation to follow a symlink.
            return root.joinpath(*parts)
        if stat.S_ISLNK(info.st_mode):
            raise ArtifactDiscoveryError("symlink component in artifact member path")
        if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise ArtifactDiscoveryError("non-directory artifact path component")
        if index == len(parts) - 1 and not stat.S_ISREG(info.st_mode):
            raise ArtifactDiscoveryError("artifact member is not a regular file")
    return candidate


def _file_digest(path: Path) -> tuple[int, str]:
    """Stream bytes, refusing final-component symlinks and an in-flight change."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ArtifactDiscoveryError("artifact member is not a regular file")
        digest = hashlib.sha256()
        total = 0
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            total += len(block)
        after = os.fstat(handle.fileno())
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or total != after.st_size:
        raise ArtifactDiscoveryError("artifact changed while being read")
    return total, digest.hexdigest()


def _json_document(root: Path, relative: str) -> tuple[dict[str, Any], int, str]:
    path = _project_file(root, relative)
    if not path.exists():
        raise FileNotFoundError(relative)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ArtifactDiscoveryError("artifact metadata is not a safe regular file")
        data = handle.read()
        after = os.fstat(handle.fileno())
    if len(data) != after.st_size or (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
    ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ArtifactDiscoveryError("artifact metadata changed during verification")
    size, digest = len(data), hashlib.sha256(data).hexdigest()
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for k, v in pairs:
            if k in value:
                raise ArtifactDiscoveryError("duplicate JSON keys in artifact metadata")
            value[k] = v
        return value
    try:
        document = json.loads(data, object_pairs_hook=unique,
                              parse_constant=lambda _ : (_ for _ in ()).throw(
                                  ArtifactDiscoveryError("non-finite JSON metadata")))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ArtifactDiscoveryError("unreadable artifact JSON") from exc
    if not isinstance(document, dict):
        raise ArtifactDiscoveryError("artifact metadata must be a JSON object")
    return document, size, digest


def _member(root: Path, role: str, relative: str, expected: str | None,
            problems: list[tuple[str, str]], *, expected_size: int | None = None) -> ArtifactFile:
    if not isinstance(expected, str) or not _SHA.fullmatch(expected):
        raise ArtifactDiscoveryError("artifact member lacks valid recorded SHA-256")
    path = _project_file(root, relative)
    if not path.exists():
        problems.append(("missing", f"{role}: missing {relative}"))
        return ArtifactFile(role, relative, expected, expected_size or 0)
    try:
        size, digest = _file_digest(path)
    except OSError as exc:
        problems.append(("incomplete", f"{role}: cannot read {relative}: {type(exc).__name__}"))
        return ArtifactFile(role, relative, expected, expected_size or 0)
    if expected_size is not None and size != expected_size:
        problems.append(("changed", f"{role}: size differs from recorded value: {relative}"))
    if digest != expected:
        problems.append(("changed", f"{role}: SHA-256 differs from recorded value: {relative}"))
    return ArtifactFile(role, relative, expected, expected_size if expected_size is not None else size)


def _table_check(root: Path, relative: str, metadata: dict[str, Any], problems: list[tuple[str, str]]) -> None:
    """Check C5 schema and row count, without loading the observation table."""
    path = _project_file(root, relative)
    if not path.is_file():
        return
    columns = metadata.get("columns")
    expected_rows = metadata.get("row_count")
    if (not isinstance(columns, list) or not columns or
            any(not isinstance(col, str) or not col for col in columns) or
            len(set(columns)) != len(columns) or
            type(expected_rows) is not int or expected_rows < 0):
        problems.append(("incomplete", f"dataset schema or row count invalid: {relative}"))
        return
    try:
        delimiter = "\t" if relative.endswith(".tsv") else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = csv.reader(handle, delimiter=delimiter)
            if next(rows, None) != columns:
                problems.append(("changed", f"dataset header differs from manifest: {relative}"))
                return
            count = 0
            for row in rows:
                if len(row) != len(columns):
                    problems.append(("changed", f"dataset row width differs from manifest: {relative}"))
                    return
                count += 1
            if count != expected_rows:
                problems.append(("changed", f"dataset row count differs from manifest: {relative}"))
    except (OSError, UnicodeError, csv.Error) as exc:
        problems.append(("incomplete", f"dataset cannot be parsed: {relative} ({type(exc).__name__})"))


def _status(problems: list[tuple[str, str]]) -> str:
    for state in ("unsafe", "missing", "changed", "incomplete", "unsupported"):
        if any(kind == state for kind, _ in problems):
            return state
    return "verified"


def _verify_lineage(root: Path, manifest_relative: str, manifest: dict[str, Any],
                    event: dict[str, Any], outputs: list[tuple[str, str, dict[str, Any]]],
                    problems: list[tuple[str, str]]) -> bool:
    """Verify C6's event identity and membership; source paths are never followed blindly."""
    from ml_lab.data.xml_collection_provenance import verify_collection_event

    try:
        audit = verify_collection_event(event, verify_sources=False, verify_outputs=False)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        problems.append(("changed", f"C6 provenance event integrity failed: {exc}"))
        return False
    if audit["status"] != "verified" or event.get("recipe", {}).get("snapshot") != manifest.get("recipe"):
        problems.append(("changed", "C6 provenance recipe or event differs from collection manifest"))
        return False
    if "column_lineage" in manifest:
        from ml_lab.data.xml_collection_provenance import _hash
        if event.get("column_lineage_sha256") != _hash(manifest["column_lineage"]):
            problems.append(("changed", "C6 provenance column identities differ from collection manifest"))
            return False
    elif event.get("column_lineage_sha256") is not None:
        problems.append(("changed", "C6 provenance column identities missing from collection manifest"))
        return False
    from ml_lab.data.xml_collection_provenance import _hash
    if (("relationships" in manifest) != ("relationships_sha256" in event) or
            ("relationships" in manifest and event["relationships_sha256"] != _hash(manifest["relationships"]))):
        problems.append(("changed", "C6 provenance relationship identities differ from collection manifest"))
        return False
    if Path(str(event.get("manifest_path", ""))).name != Path(manifest_relative).name:
        problems.append(("changed", "C6 recorded manifest does not match collection manifest"))
        return False
    claimed_outputs = event.get("outputs")
    expected = [("consolidated_main" if role == "main_dataset" else "supplemental_child",
                 str(meta["sha256"]), str(meta["path"])) for role, _relative, meta in outputs]
    observed = [(entry.get("role"), entry.get("sha256"), entry.get("path"))
                for entry in claimed_outputs if isinstance(entry, dict)] if isinstance(claimed_outputs, list) else []
    if observed != expected:
        problems.append(("changed", "C6 outputs differ from C5 declared datasets"))
        return False
    if (event.get("source_root") != manifest.get("root_path") or
            event.get("manifest_path") != str(outputs[0][2].get("path")) + ".collection.json"):
        problems.append(("changed", "C6 original source root or manifest path differs from collection"))
        return False
    manifest_sources = manifest.get("sources")
    event_sources = event.get("sources")
    if not isinstance(manifest_sources, list) or not isinstance(event_sources, list) or len(manifest_sources) != len(event_sources):
        problems.append(("changed", "C6 source inventory differs from collection"))
        return False
    for original, attested in zip(manifest_sources, event_sources):
        if not isinstance(original, dict) or not isinstance(attested, dict) or any(
            original.get(key) != attested.get(key) for key in (
                "relative_path", "sha256", "root_record_count", "output_row_count",
                "child_row_counts", "missing_field_ids")
        ):
            problems.append(("changed", "C6 source evidence differs from collection"))
            return False
    # The event carries historical absolute paths. For a moved project, those
    # paths are descriptive, not resolvers; never follow external locations.
    source_paths = [str(item.get("path", "")) for item in event.get("sources", [])]
    output_paths = [str(item.get("path", "")) for item in event.get("outputs", [])]
    output_paths.append(str(event.get("manifest_path", "")))
    if not all(Path(p).is_absolute() for p in source_paths + output_paths):
        return False
    try:
        # Only verify recorded absolute paths if every one resolves exactly to
        # a *known, safe* project-local file. Outside-project XML sources or
        # pre-relocation paths do not grant authority to access arbitrary files.
        for path in source_paths + output_paths:
            rel = Path(path).relative_to(root).as_posix()
            secure = _project_file(root, rel)
            if not secure.is_file():
                return False
        audit = verify_collection_event(event, verify_sources=True, verify_outputs=True)
    except (ValueError, OSError, KeyError, TypeError, ArtifactDiscoveryError):
        return False
    return audit.get("status") == "verified"


def _collection(root: Path, relative: str) -> DiscoveredArtifact:
    manifest, msize, mhash = _json_document(root, relative)
    if manifest.get("schema") != _COLLECTION_SCHEMA:
        raise ArtifactUnsupportedError("unsupported XML collection producer schema")
    main = manifest.get("main_dataset")
    if not isinstance(main, dict) or not isinstance(main.get("path"), str):
        raise ArtifactDiscoveryError("collection manifest lacks main dataset")
    table = relative.removesuffix(".collection.json")
    if not table.endswith((".csv", ".tsv")) or Path(str(main["path"])).name != Path(table).name:
        raise ArtifactDiscoveryError("main dataset is not the manifest's companion table")
    problems: list[tuple[str, str]] = []
    members: list[ArtifactFile] = [ArtifactFile("manifest", relative, mhash, msize)]
    members.append(_member(root, "main_dataset", table, main.get("sha256"), problems))
    outputs = [("main_dataset", table, main)]
    children = manifest.get("child_datasets", [])
    if not isinstance(children, list):
        raise ArtifactDiscoveryError("collection child datasets must be a list")
    seen = {Path(table).name}
    for child in children:
        if not isinstance(child, dict) or not isinstance(child.get("path"), str):
            raise ArtifactDiscoveryError("invalid child dataset record")
        # Only basename derived from C5's deterministic child naming is used.
        name = Path(str(child["path"])).name
        if (not name.startswith(Path(table).stem + "__") or
                not name.endswith(Path(table).suffix) or name in seen or
                Path(str(child["path"])).parent != Path(str(main["path"])).parent):
            raise ArtifactDiscoveryError("unsafe or inconsistent collection child table path")
        seen.add(name)
        rel = (Path(table).parent / name).as_posix()
        outputs.append(("child_dataset", rel, child))
        members.append(_member(root, "child_dataset", rel, child.get("sha256"), problems))
    from ml_lab.data.xml_null_export import encoding_manifest
    expected_encoding = encoding_manifest()
    for _role, table_relative, entry in outputs:
        if entry.get("null_encoding") != expected_encoding:
            problems.append(("incomplete", f"unrecognized XML null/empty encoding: {table_relative}"))
        _table_check(root, table_relative, entry, problems)
    lineage_state = "descriptive"
    event_id = None
    c6_verified = False
    provenance = manifest.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ArtifactDiscoveryError("invalid provenance declaration")
    if provenance.get("status") == "recorded":
        event_relative = table + ".provenance.json"
        if (Path(str(provenance.get("path", ""))).name != Path(event_relative).name or
                not isinstance(provenance.get("event_id"), str) or
                not provenance["event_id"].startswith("event:sha256:")):
            raise ArtifactDiscoveryError("invalid recorded C6 event identity or path")
        members.append(_member(root, "provenance", event_relative, provenance.get("sha256"), problems))
        event_id = provenance["event_id"]
        lineage_state = "recorded_unverified"
        if all(kind != "missing" and kind != "unsafe" for kind, _ in problems):
            try:
                event, _, _ = _json_document(root, event_relative)
                if event.get("event_id") != event_id:
                    problems.append(("changed", "C6 event ID differs from collection manifest"))
                else:
                    c6_verified = _verify_lineage(root, relative, manifest, event, outputs, problems)
            except (OSError, ValueError) as exc:
                problems.append(("incomplete", f"C6 provenance unreadable: {exc}"))
    elif provenance.get("status") not in ("not_recorded", None):
        raise ArtifactUnsupportedError("unsupported collection provenance status")
    descriptor = InternalArtifactDescriptor(
        kind="xml_collection", producer_schema=_COLLECTION_SCHEMA,
        primary_path=relative, files=tuple(members), observation_kind="aligned_records",
        lineage_state=lineage_state, lineage_event_id=event_id,
    )
    status = _status(problems)
    verification = ArtifactVerification(
        descriptor.artifact_id, status, tuple(item.path for item in members if
            not any(item.path in message for _, message in problems)),
        authoritative_lineage_verified=c6_verified and status == "verified",
        problems=tuple(message for _, message in problems),
    )
    return DiscoveredArtifact(descriptor, verification, "xml_collection_manifest")


def _typed(root: Path, relative: str, *, preview: bool) -> DiscoveredArtifact:
    document, size, digest = _json_document(root, relative)
    claimed_id = Path(relative).stem
    if not _SHA.fullmatch(claimed_id):
        raise ArtifactDiscoveryError("typed XML manifest requires content-hash filename")
    problems: list[tuple[str, str]] = []
    if claimed_id != digest:
        problems.append(("changed", "typed XML manifest SHA-256 differs from its filename"))
    schema = _PREVIEW_SCHEMA if preview else _RECORD_SCHEMA
    if document.get("schema") != schema:
        raise ArtifactUnsupportedError("unsupported typed XML producer schema")
    members: list[ArtifactFile] = [ArtifactFile("manifest", relative, claimed_id, size)]
    if preview:
        # Validate using the producer's original structural-only contract.
        try:
            from ml_lab.data.xml_typed_artifacts import _validated
            if document.get("scope") != "bounded_snapshot" or document.get("registered_dataset") is not False:
                raise ValueError("not a bounded snapshot")
            _validated(document.get("preview"))
        except (ValueError, TypeError, KeyError) as exc:
            problems.append(("incomplete", f"typed preview declaration invalid: {exc}"))
        kind = "xml_typed_preview"
    else:
        if (document.get("complete") is not True or document.get("truncated") is not False or
                document.get("registered_dataset") is not False or document.get("encoding") != "none" or
                document.get("records_format") != "jsonl" or not _SHA.fullmatch(str(document.get("records_sha256", ""))) or
                type(document.get("records_bytes")) is not int or document["records_bytes"] < 0):
            problems.append(("incomplete", "typed record materialization is not a complete supported publication"))
        else:
            records_path = (Path(relative).parent / (document["records_sha256"] + ".jsonl")).as_posix()
            members.append(_member(root, "records", records_path, document["records_sha256"], problems,
                                   expected_size=document["records_bytes"]))
        kind = "xml_typed_materialization"
    descriptor = InternalArtifactDescriptor(
        kind=kind, producer_schema=schema, primary_path=relative,
        files=tuple(members), observation_kind="structural_only", lineage_state="descriptive",
    )
    status = _status(problems)
    if status == "verified":
        try:
            if preview:
                from ml_lab.data.xml_typed_artifacts import read_typed_preview
                read_typed_preview(root, claimed_id)
            else:
                from ml_lab.data.xml_typed_materialize import verify_typed_xml_materialization
                verify_typed_xml_materialization(root, claimed_id)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            problems.append(("incomplete", f"producer's native verifier rejected typed XML artifact: {exc}"))
            status = _status(problems)
    verification = ArtifactVerification(descriptor.artifact_id, status,
                                        tuple(item.path for item in members if not any(item.path in detail for _, detail in problems)),
                                        problems=tuple(detail for _, detail in problems))
    return DiscoveredArtifact(descriptor, verification, "typed_xml_snapshot" if preview else "typed_xml_records")


def _experiment_artifacts(root: Path) -> tuple[list[DiscoveredArtifact], list[DiscoveryIssue]]:
    """Inspect existing registry metadata via an immutable SQLite read-only view.

    Never call ExperimentStore(): its constructor runs schema migration and may
    create or alter the database. SQLite immutable mode avoids journal creation,
    but may omit uncheckpointed WAL transactions. This is recorded as an issue.
    """
    relative = "analysis/ml_lab/experiments.sqlite3"
    try:
        db_path = _project_file(root, relative)
    except ArtifactDiscoveryError as exc:
        return [], [DiscoveryIssue(relative, "unsafe", str(exc))]
    if not db_path.exists():
        return [], []
    issues: list[DiscoveryIssue] = []
    wal_path = Path(str(db_path) + "-wal")
    if wal_path.exists():
        issues.append(DiscoveryIssue(relative, "incomplete", "active SQLite WAL may contain uncheckpointed artifacts; read-only discovery may be stale"))
    uri = "file:" + quote(str(db_path), safe="/") + "?mode=ro&immutable=1"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (2, 3):
                return [], issues + [DiscoveryIssue(relative, "unsupported", f"unsupported experiment schema version {version}")]
            rows = db.execute("SELECT a.artifact_id, a.relative_path, a.size_bytes, a.sha256, a.media_type "
                              "FROM artifacts AS a WHERE a.role='output' ORDER BY a.relative_path, a.artifact_id").fetchall()
            sources = {r["artifact_id"]: tuple(row[0] for row in db.execute(
                "SELECT source_artifact_id FROM artifact_sources WHERE artifact_id=? ORDER BY position", (r["artifact_id"],)))
                for r in rows}
    except (sqlite3.DatabaseError, OSError) as exc:
        return [], issues + [DiscoveryIssue(relative, "incomplete", f"cannot inspect experiment registry: {exc}")]
    results = []
    for record in rows:
        rel = record["relative_path"]
        try:
            ext = Path(rel).suffix.lower()
            role = "dataset" if ext in (".csv", ".tsv", ".parquet", ".jsonl") else "report"
            problems: list[tuple[str, str]] = []
            member = _member(root, role, rel, record["sha256"], problems,
                             expected_size=record["size_bytes"])
            descriptor = InternalArtifactDescriptor(
                "experiment_output", "ml-lab.artifact@1", rel, (member,),
                "unknown", "descriptive", None, sources.get(record["artifact_id"], ()),
            )
            status = _status(problems)
            verification = ArtifactVerification(descriptor.artifact_id, status,
                                                (rel,) if status == "verified" else (),
                                                problems=tuple(msg for _, msg in problems))
            results.append(DiscoveredArtifact(descriptor, verification, "experiment_registry"))
        except (ValueError, OSError, TypeError) as exc:
            issues.append(DiscoveryIssue(str(rel), "unsafe", str(exc)))
    return results, issues


def discover_internal_artifacts(project_root: str | Path, *,
                                include_experiments: bool = True) -> ArtifactDiscoveryReport:
    """Discover *existing* internal publications, strictly read-only.

    Scans only conventional ML_Lab output directories; excludes recovery
    checkpoints, arbitrary JSON, external datasets and legacy source XML.
    Every manifest is independently validated; bad entries become issues and
    cannot prevent other valid artifacts from being listed.
    """
    root = _root(project_root)
    found: list[DiscoveredArtifact] = []
    issues: list[DiscoveryIssue] = []
    typed_streams: list[str] = []
    for base in _SCAN_ROOTS:
        prefix = root / base
        if not prefix.exists() and not prefix.is_symlink():
            continue
        if prefix.is_symlink():
            issues.append(DiscoveryIssue(base, "unsafe", "symlinked discovery root"))
            continue
        if not prefix.is_dir():
            issues.append(DiscoveryIssue(base, "unsafe", "non-directory discovery root"))
            continue
        def scan_error(exc):
            path = Path(exc.filename or prefix)
            issues.append(DiscoveryIssue(path.relative_to(root).as_posix(), 'incomplete',
                                         f'cannot scan publication directory: {type(exc).__name__}'))
        for directory, subdirs, filenames in os.walk(prefix, followlinks=False, onerror=scan_error):
            subdirs[:] = sorted(name for name in subdirs
                                if not (Path(directory) / name).is_symlink() and
                                name not in {".git", ".venv", "node_modules", "__pycache__"})
            for filename in sorted(filenames):
                relative = (Path(directory).relative_to(root) / filename).as_posix()
                if (Path(relative).parts[:2] == ('artifacts', 'xml_typed_records') and
                        _SHA.fullmatch(Path(filename).stem) and filename.endswith('.jsonl')):
                    typed_streams.append(relative)
                # Recognized producer staging files are never ready artifacts.
                if ((Path(relative).parts[:2] == ('artifacts', 'hia_analysis') and filename.startswith('.pending-')) or
                    (Path(relative).parts[:2] in (('artifacts', 'xml_typed_records'), ('artifacts', 'xml_typed_previews'))
                     and filename.startswith('.typed-') and filename.endswith('.tmp'))):
                    issues.append(DiscoveryIssue(relative, 'incomplete', 'uncommitted producer staging file; no automatic cleanup'))
                    continue
                from .producer_adapters import adapter_for
                try:
                    adapter = adapter_for(relative)
                    if adapter is None:
                        continue
                    artifact = adapter.inspect(root, relative)
                    found.append(artifact)
                except (ValueError, OSError, TypeError) as exc:
                    status = ("unsupported" if isinstance(exc, ArtifactUnsupportedError) else
                              "unsafe" if "symlink" in str(exc).lower() or "unsafe" in str(exc).lower() else
                              "incomplete")
                    issues.append(DiscoveryIssue(relative, status, str(exc)))
    referenced = {member.path for artifact in found for member in artifact.descriptor.files}
    for stream in typed_streams:
        if stream not in referenced:
            issues.append(DiscoveryIssue(stream, 'incomplete',
                                         'typed record stream has no discovered manifest; preserve for manual investigation'))
    if include_experiments:
        extra, extra_issues = _experiment_artifacts(root)
        found.extend(extra)
        issues.extend(extra_issues)
    found.sort(key=lambda item: (item.descriptor.primary_path, item.authority, item.descriptor.artifact_id))
    issues.sort(key=lambda item: (item.path, item.status, item.detail))
    return ArtifactDiscoveryReport(tuple(found), tuple(issues))


def resolve_internal_artifact(project_root: str | Path, *, artifact_id: str | None = None,
                              primary_path: str | None = None) -> DiscoveredArtifact:
    """Resolve one existing internal artifact with an explicit, current verdict.

    Callers must request exactly one key; never choose an arbitrary publication
    when two locations have identical content identities. Invalid/unsafe entries
    are not silently coerced to generic JSON, and unverified entries are *not*
    automatically opened for scientific analysis.
    """
    from .contracts import _relative_path

    if (artifact_id is None) == (primary_path is None):
        raise ArtifactDiscoveryError("provide exactly one artifact ID or project-relative primary path")
    if artifact_id is not None and (not isinstance(artifact_id, str) or
                                    not artifact_id.startswith("internal:sha256:") or
                                    not _SHA.fullmatch(artifact_id.removeprefix("internal:sha256:"))):
        raise ArtifactDiscoveryError("invalid internal artifact ID")
    if primary_path is not None:
        try:
            _relative_path(primary_path)
        except ArtifactContractError as exc:
            raise ArtifactDiscoveryError(str(exc)) from exc
    # An explicit collection path is not an inventory query. Publications may
    # be written to any user-selected project directory. Verify that exact
    # native companion without scanning unrelated artifacts or resolving by ID.
    # The inventory and ID-only lookup retain their established scan roots.
    if primary_path is not None and primary_path.endswith(('.csv.collection.json', '.tsv.collection.json')):
        try:
            return _collection(_root(project_root), primary_path)
        except (OSError, TypeError) as exc:
            raise ArtifactDiscoveryError(f'Cannot inspect collection publication: {exc}') from exc
    report = discover_internal_artifacts(project_root)
    matches = ([item for item in report.artifacts if item.descriptor.artifact_id == artifact_id]
               if artifact_id is not None else
               [item for item in report.artifacts if item.descriptor.primary_path == primary_path])
    if len(matches) != 1:
        if not matches and primary_path is not None:
            issue = next((issue for issue in report.issues if issue.path == primary_path), None)
            if issue is not None:
                raise ArtifactDiscoveryError(f"{issue.status}: {issue.detail}")
        raise ArtifactDiscoveryError("artifact not found or content identity is ambiguous; use exact primary path")
    return matches[0]
