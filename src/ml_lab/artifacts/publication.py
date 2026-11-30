"""IAW-03: read-only publication receipt for ML_Lab XML collection producers.

A receipt is an *observation* of an already committed C5/C7 publication,
not a new source of authority, registry entry, dataset, or provenance sidecar.
Only the producer's existing manifest and IAW-02 verifier determine validity.
An incomplete export/recovery checkpoint is never promoted to a publication.
"""
from __future__ import annotations

from pathlib import Path
import stat
from typing import Any

from .discovery import (
    ArtifactDiscoveryError, ArtifactUnsupportedError, _SCAN_ROOTS,
    _collection, _project_file, _root,
)

PUBLICATION_SCHEMA = "ml-lab.internal-artifact-publication@1"


def _checkpoint_state(root: Path, relative: str) -> str:
    """Metadata-only observation of a checkpoint, never an endorsement.

    No checkpoint contents are read. Symlinked checkpoint entries are reported
    as unsafe and are never used for recovery automatically.
    """
    try:
        path = _project_file(root, relative)
        if not path.exists():
            return "absent"
        if stat.S_ISREG(path.lstat().st_mode):
            return "present_non_authoritative"
        return "unsafe"
    except (OSError, ArtifactDiscoveryError):
        return "unsafe"


def inspect_xml_collection_publication(project_root: str | Path,
                                       output: str | Path) -> dict[str, Any]:
    """Report a C5/C7 output's current artifact identity and verification state.

    Uses the *same* collection verifier as IAW-02, without scanning all project
    artifacts or opening experiment databases. This call never writes. The
    output must be inside a recognized internal output root; arbitrary CSVs,
    external data and checkpoints cannot become internal artifacts by assertion.

    A valid previously published manifest remains valid if a *later* attempted
    overwrite left a checkpoint; both facts are reported separately.
    """
    root = _root(project_root)
    path = Path(output).expanduser().absolute()
    receipt: dict[str, Any] = {
        "schema": PUBLICATION_SCHEMA,
        "status": "unpublished",
        "artifact_id": None,
        "primary_path": None,
        "verification_status": None,
        "authoritative_lineage_verified": False,
        "member_paths": [],
        "checkpoints": {"c5": "absent", "c7": "absent"},
        "problems": [],
    }
    if path.suffix.lower() not in {".csv", ".tsv"}:
        receipt["status"] = "unsupported"
        receipt["problems"].append("XML collection output must be .csv or .tsv")
        return receipt
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError:
        receipt["status"] = "not_project_local"
        receipt["problems"].append("Output is not within the selected ML_Lab project")
        return receipt
    if relative.split("/", 1)[0] not in _SCAN_ROOTS:
        receipt["status"] = "not_cataloged"
        receipt["problems"].append("Output is outside the supported internal artifact roots")
        return receipt
    receipt["primary_path"] = relative + ".collection.json"
    receipt["checkpoints"] = {
        "c5": _checkpoint_state(root, relative + ".collection.checkpoint.json"),
        "c7": _checkpoint_state(root, relative + ".c7.state.json"),
    }
    try:
        manifest = _project_file(root, receipt["primary_path"])
        if not manifest.exists():
            return receipt
        item = _collection(root, receipt["primary_path"])
    except ArtifactUnsupportedError as exc:
        receipt["status"] = "unsupported"
        receipt["problems"].append(str(exc))
        return receipt
    except (ArtifactDiscoveryError, OSError, TypeError, ValueError) as exc:
        receipt["status"] = ("unsafe" if "symlink" in str(exc).lower() or
                             "unsafe" in str(exc).lower() else "incomplete")
        receipt["problems"].append(str(exc))
        return receipt
    receipt.update({
        "status": "verified" if item.verification.status == "verified" else "needs_review",
        "artifact_id": item.descriptor.artifact_id,
        "verification_status": item.verification.status,
        "authoritative_lineage_verified": item.verification.authoritative_lineage_verified,
        "member_paths": [member.path for member in item.descriptor.files],
        "problems": list(item.verification.problems),
    })
    return receipt


def publication_receipt_after_commit(project_root: str | Path,
                                     output: str | Path) -> dict[str, Any]:
    """Best-effort *post-commit* receipt: never convert a completed export to failure.

    Producer file publication and its rollback have finished before this is
    invoked. If inspection encounters a transient filesystem or verifier error,
    return a reviewable status rather than raising and inviting an overwrite.
    """
    try:
        return inspect_xml_collection_publication(project_root, output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {
            "schema": PUBLICATION_SCHEMA, "status": "inspection_unavailable",
            "artifact_id": None, "primary_path": None,
            "verification_status": None, "authoritative_lineage_verified": False,
            "member_paths": [], "checkpoints": {"c5": "unknown", "c7": "unknown"},
            "problems": [f"Post-publication inspection unavailable: {type(exc).__name__}: {exc}"],
        }
