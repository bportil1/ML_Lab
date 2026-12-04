"""IAW-04: verified XML collection data and original structure as separate views.

This is an ephemeral read-only adapter, not a new registry or publication format.
The source topology comes only from checksum-verified original XML, never from
flattened table headers. Canonical C4 fields remain recorded (partial) evidence
until the source structures are explicitly inspected.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .discovery import (
    ArtifactDiscoveryError, _file_digest, _json_document, _project_file, _root,
    resolve_internal_artifact,
)

BUNDLE_SCHEMA = "ml-lab.xml-collection-analysis-bundle@1"
UNION_SCHEMA = "ml-lab.xml-collection-verified-source-union@1"


class XMLCollectionBundleError(ArtifactDiscoveryError):
    """This collection is unsafe, inconsistent or not fully verified."""


@dataclass(frozen=True, slots=True)
class XMLCollectionAnalysisBundle:
    artifact: dict[str, Any]
    verification: dict[str, Any]
    sources: tuple[dict[str, Any], ...]
    observations: dict[str, Any]
    structure: dict[str, Any]
    provenance: dict[str, Any]
    capabilities: dict[str, bool]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": BUNDLE_SCHEMA, "artifact": self.artifact,
                "verification": self.verification, "sources": list(self.sources),
                "observations": self.observations, "structure": self.structure,
                "provenance": self.provenance, "capabilities": self.capabilities,
                "warnings": list(self.warnings)}


def _table(meta: dict[str, Any], path: str, role: str) -> dict[str, Any]:
    return {
        "role": role, "path": path, "sha256": meta["sha256"],
        "columns": list(meta["columns"]), "row_count": meta["row_count"],
        "null_encoding": meta["null_encoding"],
        "observation_unit": "extracted_main_row" if role == "main_dataset" else "extracted_child_row",
        "node_column_mapping_status": "not_established",
    }


def _source_path(project: Path, recorded_root: object, name: str) -> tuple[Path | None, str | None, str]:
    """Use only known project-contained paths; never resolve historical external paths."""
    if not isinstance(recorded_root, str):
        return None, None, "source_root_unavailable"
    root = Path(recorded_root)
    if not root.is_absolute() or ".." in Path(name).parts or Path(name).is_absolute():
        return None, None, "invalid_source_location"
    try:
        parent = root.relative_to(project)
        relative = (parent / name).as_posix() if parent != Path(".") else name
        path = _project_file(project, relative)
    except (ValueError, ArtifactDiscoveryError):
        return None, None, "not_safely_project_local"
    if not path.is_file():
        return None, relative, "missing"
    return path, relative, "available_unverified"


def _union(structures: list[tuple[str, Any]]) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    for source, artifact in structures:
        for profile in artifact.element_profiles:
            key = profile.canonical_path  # native parser identity, not CSV path parsing
            entry = nodes.setdefault(key, {
                "id": key, "parent_id": key.rpartition("/")[0] or None,
                "kind": "element", "present_in": [], "occurrences_by_source": {},
                "repeated_in": [], "optional_in": [],
            })
            entry["present_in"].append(source)
            entry["occurrences_by_source"][source] = profile.occurrence_count
            if profile.repeated:
                entry["repeated_in"].append(source)
            if profile.optional:
                entry["optional_in"].append(source)
            for attribute in profile.attributes:
                attribute_id = f"attribute:{key}@{attribute.name}"
                a = nodes.setdefault(attribute_id, {
                    "id": attribute_id, "parent_id": key,
                    "kind": "attribute", "present_in": [], "occurrences_by_source": {},
                    "repeated_in": [], "optional_in": [],
                })
                a["present_in"].append(source)
                a["occurrences_by_source"][source] = attribute.occurrence_count
    for node in nodes.values():
        if node["parent_id"] is not None and node["parent_id"] not in nodes:
            raise XMLCollectionBundleError("verified XML source has missing structural parent")
        for field in ("present_in", "repeated_in", "optional_in"):
            node[field].sort()
        node["source_count"] = len(node["present_in"])
        node["total_occurrences"] = sum(node["occurrences_by_source"].values())
        node["missing_source_count"] = len(structures) - node["source_count"]
    return {"schema": UNION_SCHEMA, "source_ids": sorted(s for s, _ in structures),
            "nodes": [nodes[k] for k in sorted(nodes)], "node_count": len(nodes),
            "semantics": "observed_source_topology_not_statistical_dependence"}


def resolve_xml_collection_analysis_bundle(
    project_root: str | Path, *, artifact_id: str | None = None,
    primary_path: str | None = None, inspect_sources: bool = False,
) -> XMLCollectionAnalysisBundle:
    """Resolve one verified internal collection as a compound read-only artifact.

    Default is fast: table references and recorded canonical C4 fields only.
    Set ``inspect_sources=True`` to checksum-verify and re-inspect original
    project-local source XML; original sources outside the project are never
    followed implicitly. Partial coverage is explicitly reported as partial.
    No node/column mappings or statistical estimates are fabricated.
    """
    if type(inspect_sources) is not bool:
        raise XMLCollectionBundleError("inspect_sources must be boolean")
    project = _root(project_root)
    found = resolve_internal_artifact(project, artifact_id=artifact_id, primary_path=primary_path)
    if found.descriptor.kind != "xml_collection":
        raise XMLCollectionBundleError("artifact is not an XML collection")
    if found.verification.status != "verified":
        raise XMLCollectionBundleError(
            "collection integrity failed: " + "; ".join(found.verification.problems))
    manifest, _, actual_sha = _json_document(project, found.descriptor.primary_path)
    anchor = next(f for f in found.descriptor.files if f.path == found.descriptor.primary_path)
    if actual_sha != anchor.sha256:
        raise XMLCollectionBundleError("manifest changed during resolution")
    recipe = manifest.get("recipe")
    sources = manifest.get("sources")
    if (not isinstance(recipe, dict) or recipe.get("schema") != "ml-lab.xml-collection-recipe@1" or
            recipe.get("structural_recipe_validated") is not True or not isinstance(sources, list)):
        raise XMLCollectionBundleError("missing validated original C4 source/recipe evidence")
    alignment = recipe.get("null_alignment")
    fields = alignment.get("fields") if isinstance(alignment, dict) else None
    if not isinstance(fields, list):
        raise XMLCollectionBundleError("canonical field evidence missing")

    members = list(found.descriptor.files)
    main_members = [m for m in members if m.role == "main_dataset"]
    child_members = [m for m in members if m.role == "child_dataset"]
    provenance_members = [m for m in members if m.role == "provenance"]
    if len(main_members) != 1:
        raise XMLCollectionBundleError("main table identity is inconsistent")
    children = manifest.get("child_datasets", [])
    if not isinstance(children, list) or len(children) != len(child_members):
        raise XMLCollectionBundleError("child-table identity is inconsistent")
    obs_main = _table(manifest["main_dataset"], main_members[0].path, "main_dataset")
    obs_children = []
    for meta, member in zip(children, child_members):
        child = _table(meta, member.path, "child_dataset")
        child["name"] = meta["name"]
        obs_children.append(child)
    observations = {
        "main": obs_main, "children": obs_children,
        "record_provenance_columns": [c for c in ("__source_file", "__source_row", "__source_record_id",
                                               "__source_output_id", "__source_nested_occurrences")
                                      if c in obs_main["columns"]],
        "independence_status": "not_assumed; main/child rows may be repeated or exploded",
        "relationships": manifest.get("relationships"),
        "relationship_status": "recorded" if manifest.get("relationships") else "legacy_unverified",
    }

    source_reports: list[dict[str, Any]] = []
    inspected: list[tuple[str, Any]] = []
    warnings: list[str] = []
    names: set[str] = set()
    for item in sources:
        if not isinstance(item, dict) or not isinstance(item.get("relative_path"), str):
            raise XMLCollectionBundleError("invalid source record")
        source_id = item["relative_path"]
        if source_id in names:
            raise XMLCollectionBundleError("duplicate source ID")
        names.add(source_id)
        report: dict[str, Any] = {
            "source_id": source_id, "recorded_sha256": item.get("sha256"),
            "root_record_count": item.get("root_record_count"),
            "output_row_count": item.get("output_row_count"),
            "missing_field_ids": item.get("missing_field_ids", []),
            "project_relative_path": None, "structure_status": "not_inspected",
        }
        if inspect_sources:
            path, relative, state = _source_path(project, manifest.get("root_path"), source_id)
            report["project_relative_path"] = relative
            report["structure_status"] = state
            if path is not None:
                try:
                    original = _file_digest(path)
                    if original[1] != item.get("sha256"):
                        report["structure_status"] = "changed"
                    else:
                        from ml_lab.data.xml_ingest import inspect_xml_structure
                        artifact = inspect_xml_structure(path)
                        if artifact.source_sha256 != original[1] or _file_digest(path) != original:
                            report["structure_status"] = "changed_during_inspection"
                        else:
                            report["structure_status"] = "verified"
                            inspected.append((source_id, artifact))
                except (OSError, ValueError) as exc:
                    report["structure_status"] = "unavailable:" + type(exc).__name__
            if report["structure_status"] != "verified":
                warnings.append(f"Source topology unavailable for {source_id}: {report['structure_status']}")
        source_reports.append(report)

    complete = inspect_sources and len(inspected) == len(source_reports) and bool(source_reports)
    topology = _union(inspected) if inspected else None
    if complete and topology is not None:
        # The complete observed source union should contain every element
        # referenced by the reviewed C4 field inventory. These are original
        # parser identities, never inferred from flattened column names.
        elements = {node["id"] for node in topology["nodes"] if node["kind"] == "element"}
        record_root = recipe.get("record_root_canonical_path")
        if record_root not in elements:
            raise XMLCollectionBundleError("reviewed record root is absent from verified source topology")
        if any(not isinstance(field, dict) or
               field.get("source_element_canonical_path") not in elements for field in fields):
            raise XMLCollectionBundleError("C4 field inventory disagrees with verified source topology")
    status = ("verified_complete" if complete else "verified_partial" if inspected else
              "not_inspected" if not inspect_sources else "recorded_fields_only")
    if not complete:
        warnings.append("Recorded C4 fields are not the complete original XML structure")
    warnings.append("Node-to-observation-column mappings require IAW-05; no such mapping is inferred")
    return XMLCollectionAnalysisBundle(
        artifact=found.descriptor.to_dict(), verification=found.verification.to_dict(),
        sources=tuple(source_reports), observations=observations,
        structure={
            "status": status, "topology": topology,
            "record_root_canonical_path": recipe.get("record_root_canonical_path"),
            "recorded_canonical_fields": fields,
            "field_evidence_status": "producer_recorded_not_complete_topology",
            "source_count": len(source_reports), "verified_structure_source_count": len(inspected),
            "node_column_mapping_status": "pending_iaw05",
        },
        provenance={
            "event_id": found.descriptor.lineage_event_id,
            "event_path": provenance_members[0].path if provenance_members else None,
            "lineage_status": found.descriptor.lineage_state,
            "authoritative_lineage_verified": found.verification.authoritative_lineage_verified,
            "recipe_schema": recipe["schema"],
        },
        capabilities={"verified_observation_tables": True, "complete_original_topology": complete,
                      "partial_original_topology": bool(inspected) and not complete,
                      "canonical_field_evidence": True, "node_observation_mapping": False,
                      "hia_statistics_ready": False},
        warnings=tuple(warnings),
    )
