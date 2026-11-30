"""IAW-01: storage-agnostic contract for artifacts produced *inside* ML_Lab.

A descriptor describes a *claimed* publication, never a verified one. Existing
XML manifests, C6 provenance events, experiment artifacts and typed XML stores
remain authoritative in their respective domains. This module has no filesystem
side effects and does not create a database or silently import external data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping

ARTIFACT_SCHEMA = "ml-lab.internal-artifact-descriptor@1"
KINDS = frozenset({
    "xml_collection", "xml_typed_preview", "xml_typed_materialization",
    "derived_dataset", "experiment_output", "analysis_result",
})
ROLES = frozenset({
    "manifest", "main_dataset", "child_dataset", "provenance",
    "structure", "mapping", "dataset", "records", "report", "model",
})
OBSERVATION_KINDS = frozenset({"aligned_records", "structural_only", "result_only", "unknown"})
LINEAGE_STATES = frozenset({"recorded_unverified", "descriptive", "unrecorded"})
VERIFY_STATES = frozenset({
    "unverified", "verified", "changed", "missing", "unsafe",
    "incomplete", "unsupported",
})
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_SCHEMA = re.compile(r"ml-lab\.[a-z0-9_-]+(?:\.[a-z0-9_-]+)*@[1-9][0-9]*\Z")


class ArtifactContractError(ValueError):
    """Unsupported or inconsistent *descriptor*, not a filesystem verdict."""


def _digest(value: object) -> str:
    try:
        data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ArtifactContractError("artifact identity must be JSON-serializable") from exc
    return hashlib.sha256(data).hexdigest()


def _relative_path(path: object) -> str:
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise ArtifactContractError("artifact file paths must be nonempty POSIX relative paths")
    if (path.startswith("/") or PureWindowsPath(path).drive or
            any(part in ("", ".", "..") for part in path.split("/")) or
            PurePosixPath(path).as_posix() != path):
        raise ArtifactContractError("artifact file paths must be canonical and project-relative")
    return path


def _fields(raw: object, fields: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != fields:
        raise ArtifactContractError(f"{name} has missing or unrecognized fields")
    return raw


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """A claimed project-relative file identity; no file is read or trusted."""

    role: str
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or self.role not in ROLES:
            raise ArtifactContractError("unsupported artifact member role")
        _relative_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA.fullmatch(self.sha256):
            raise ArtifactContractError("artifact member requires lowercase SHA-256")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ArtifactContractError("artifact member size must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "path": self.path, "sha256": self.sha256,
                "size_bytes": self.size_bytes}

    @classmethod
    def from_dict(cls, raw: object) -> "ArtifactFile":
        values = _fields(raw, {"role", "path", "sha256", "size_bytes"}, "artifact member")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class InternalArtifactDescriptor:
    """One logical, published, ML_Lab-produced artifact with its file inventory.

    The content identity is independent of the absolute project root and current
    relative file location. ``source_artifact_ids`` may contain legacy IDs; they
    are *claims*, not authoritative verified lineage. A C6 provenance event is
    only authoritative after its own verifier succeeds (IAW-02).
    """

    kind: str
    producer_schema: str
    primary_path: str
    files: tuple[ArtifactFile, ...]
    observation_kind: str = "unknown"
    lineage_state: str = "unrecorded"
    lineage_event_id: str | None = None
    source_artifact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in KINDS:
            raise ArtifactContractError("unsupported internal artifact kind")
        if not isinstance(self.producer_schema, str) or not _SCHEMA.fullmatch(self.producer_schema):
            raise ArtifactContractError("producer schema must be a versioned ml-lab schema")
        _relative_path(self.primary_path)
        if (not isinstance(self.files, tuple) or not self.files or
                any(not isinstance(item, ArtifactFile) for item in self.files)):
            raise ArtifactContractError("files must be a nonempty tuple of ArtifactFile")
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)) or self.primary_path not in paths:
            raise ArtifactContractError("primary file must be present and file paths unique")
        primary = next(item for item in self.files if item.path == self.primary_path)
        if self.kind == "xml_collection" and not self.primary_path.endswith(
                (".csv.collection.json", ".tsv.collection.json")):
            raise ArtifactContractError("XML collection primary must be its collection manifest")
        if primary.role not in {"manifest", "dataset", "report", "model"}:
            raise ArtifactContractError("primary file must be a manifest, dataset, report, or model")
        if self.observation_kind not in OBSERVATION_KINDS:
            raise ArtifactContractError("unsupported observation classification")
        if self.lineage_state not in LINEAGE_STATES:
            raise ArtifactContractError("unsupported lineage classification")
        if not isinstance(self.source_artifact_ids, tuple) or any(
                not isinstance(item, str) or not item.strip() for item in self.source_artifact_ids
        ) or len(set(self.source_artifact_ids)) != len(self.source_artifact_ids):
            raise ArtifactContractError("source artifact references must be unique nonempty strings")
        if self.lineage_state == "recorded_unverified":
            if (not isinstance(self.lineage_event_id, str) or not self.lineage_event_id.strip()
                    or not any(member.role == "provenance" for member in self.files)):
                raise ArtifactContractError("recorded lineage requires an event ID and provenance file")
        elif self.lineage_event_id is not None:
            raise ArtifactContractError("lineage event ID requires recorded lineage status")
        if self.kind == "xml_collection":
            if self.producer_schema != "ml-lab.xml-collection-materialization@1":
                raise ArtifactContractError("XML collection requires its C5 materialization schema")
            if (primary.role != "manifest" or self.observation_kind != "aligned_records" or
                    [item.path for item in self.files if item.role == "main_dataset"]
                    != [self.primary_path.removesuffix(".collection.json")]):
                raise ArtifactContractError("XML collection requires the adjacent aligned main dataset")

    @property
    def artifact_id(self) -> str:
        anchor = next(item for item in self.files if item.path == self.primary_path)
        return "internal:sha256:" + _digest({
            "kind": self.kind, "producer_schema": self.producer_schema,
            "primary_sha256": anchor.sha256,
        })

    def to_dict(self) -> dict[str, Any]:
        return {"schema": ARTIFACT_SCHEMA, "artifact_id": self.artifact_id,
                "origin": "ml_lab_generated", "kind": self.kind,
                "producer_schema": self.producer_schema, "primary_path": self.primary_path,
                "files": [item.to_dict() for item in self.files],
                "observation_kind": self.observation_kind,
                "lineage": {"state": self.lineage_state, "event_id": self.lineage_event_id,
                            "source_artifact_ids": list(self.source_artifact_ids)}}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_dict(cls, raw: object) -> "InternalArtifactDescriptor":
        payload = _fields(raw, {"schema", "artifact_id", "origin", "kind", "producer_schema",
                                "primary_path", "files", "observation_kind", "lineage"},
                          "internal artifact descriptor")
        if payload["schema"] != ARTIFACT_SCHEMA or payload["origin"] != "ml_lab_generated":
            raise ArtifactContractError("unsupported artifact schema or origin")
        lineage = _fields(payload["lineage"], {"state", "event_id", "source_artifact_ids"}, "lineage")
        if not isinstance(payload["files"], list) or not isinstance(lineage["source_artifact_ids"], list):
            raise ArtifactContractError("files and source IDs must be JSON arrays")
        descriptor = cls(payload["kind"], payload["producer_schema"], payload["primary_path"],
                         tuple(ArtifactFile.from_dict(item) for item in payload["files"]),
                         payload["observation_kind"], lineage["state"], lineage["event_id"],
                         tuple(lineage["source_artifact_ids"]))
        if payload["artifact_id"] != descriptor.artifact_id:
            raise ArtifactContractError("artifact identity does not match its content anchor")
        return descriptor

    @classmethod
    def from_json(cls, text: str) -> "InternalArtifactDescriptor":
        if not isinstance(text, str):
            raise ArtifactContractError("descriptor JSON must be text")
        def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ArtifactContractError(f"duplicate artifact JSON key: {key}")
                result[key] = value
            return result
        try:
            payload = json.loads(text, object_pairs_hook=reject_duplicate,
                                 parse_constant=lambda _: (_ for _ in ()).throw(
                                     ArtifactContractError("non-finite JSON value")))
        except ArtifactContractError:
            raise
        except (ValueError, RecursionError, TypeError) as exc:
            raise ArtifactContractError("invalid artifact descriptor JSON") from exc
        return cls.from_dict(payload)


@dataclass(frozen=True, slots=True)
class ArtifactVerification:
    """Separate resolver result; description alone is always unverified.

    This is only a result shape. No code in IAW-01 emits a verified result.
    """

    artifact_id: str
    status: str = "unverified"
    verified_files: tuple[str, ...] = ()
    authoritative_lineage_verified: bool = False
    problems: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise ArtifactContractError("verification requires an artifact ID")
        if self.status not in VERIFY_STATES:
            raise ArtifactContractError("unsupported verification status")
        if (not isinstance(self.verified_files, tuple) or
                any(not isinstance(path, str) for path in self.verified_files)):
            raise ArtifactContractError("verified_files must be a tuple of paths")
        for path in self.verified_files:
            _relative_path(path)
        if type(self.authoritative_lineage_verified) is not bool:
            raise ArtifactContractError("lineage verification must be boolean")
        if (not isinstance(self.problems, tuple) or
                any(not isinstance(problem, str) or not problem for problem in self.problems)):
            raise ArtifactContractError("verification problems must be a tuple of descriptions")
        if self.authoritative_lineage_verified and self.status != "verified":
            raise ArtifactContractError("authoritative lineage cannot be verified if artifact is not verified")
        if self.status == "verified" and not self.verified_files:
            raise ArtifactContractError("verified status requires at least one checked member")

    def to_dict(self) -> dict[str, Any]:
        return {"artifact_id": self.artifact_id, "status": self.status,
                "verified_files": list(self.verified_files),
                "authoritative_lineage_verified": self.authoritative_lineage_verified,
                "problems": list(self.problems)}
