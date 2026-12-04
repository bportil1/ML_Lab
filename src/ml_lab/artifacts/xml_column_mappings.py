"""IAW-05: verified canonical XML field -> observation-column bindings.

No CSV-header parsing, no statistical independence claims, no project writes.
New C5/C7 manifests contain producer-registered identities; older manifests
may be reconciled only by bounded reinspection of *every* verified XML input.
"""
from __future__ import annotations

from ml_lab.data.xml_relational_export import METADATA, main_metadata, RECORD_ID, PARENT_ID, extract_relational_source

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_lab.data.xml_collection_column_lineage import COLUMN_LINEAGE_SCHEMA
from ml_lab.data.xml_null_export import COMMENTS

from .discovery import _file_digest, _json_document, _project_file, _root
from .xml_collection_bundle import (
    XMLCollectionBundleError, _source_path, resolve_xml_collection_analysis_bundle,
)

MAPPING_SCHEMA = "ml-lab.xml-collection-observation-mappings@1"
_SUPPORTED_STRATEGIES = frozenset({
    "direct", "first", "last", "join", "aggregate", "explode_rows",
    "count", "keep_nested", "pivot", "separate_table", "link",
})
_SCALAR_DIRECT = frozenset({"direct", "separate_table"})
_REDUCED = frozenset({"first", "last", "aggregate", "join"})


class XMLCollectionMappingError(XMLCollectionBundleError):
    """Reported producer metadata is inconsistent with a verified collection."""


@dataclass(frozen=True, slots=True)
class XMLCollectionColumnMappingReport:
    artifact_id: str
    status: str
    evidence: str
    mappings: tuple[dict[str, Any], ...]
    unmapped_columns: tuple[dict[str, str], ...]
    unmapped_field_ids: tuple[str, ...]
    warnings: tuple[str, ...]
    source_topology_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MAPPING_SCHEMA, "artifact_id": self.artifact_id,
            "status": self.status, "evidence": self.evidence,
            "mappings": list(self.mappings),
            "unmapped_columns": list(self.unmapped_columns),
            "unmapped_field_ids": list(self.unmapped_field_ids),
            "warnings": list(self.warnings),
            "source_topology_status": self.source_topology_status,
            "semantics": "extraction_lineage_only_not_statistical_independence",
        }


def _legacy_lineage(project: Path, bundle: Any, manifest: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Conservatively reconstruct old exporter identities from original sources.

    Never guess based on column labels. Reinspect every verified source; dynamic pivots still need recorded producer lineage.
    """
    if bundle.structure["status"] != "verified_complete":
        return None, "Legacy manifests need all original XML sources checksum-verified for mapping"
    recipe = manifest["recipe"]
    sources = recipe["selected_sources"]
    if any(rule.get("strategy") == "pivot" for rule in recipe.get("rules", [])):
        return None, "Dynamic pivot columns cannot be certified from legacy headers"

    from ml_lab.data.xml_ingest import inspect_xml_structure
    from ml_lab.data.xml_preview import preview_xml_tabularization
    from ml_lab.data.xml_collection_columns import register_collection_columns
    from ml_lab.data.xml_collection_export import _rules_for
    from ml_lab.data.xml_collection_column_lineage import build_xml_collection_column_lineage

    main: OrderedDict[str, tuple[Any, ...]] = OrderedDict()
    main_seen: dict[tuple[Any, ...], str] = {}
    child: OrderedDict[str, dict[str, Any]] = OrderedDict()
    relationships = manifest.get("relationships")
    for source in sources:
        path, _, state = _source_path(project, manifest["root_path"], source["relative_path"])
        if path is None or state != "available_unverified":
            return None, "Original XML unavailable for legacy reconciliation"
        before = _file_digest(path)
        if "sha256:" + before[1] != source["source_fingerprint"]:
            return None, "Original XML fingerprint differs from C4 evidence"
        structure = inspect_xml_structure(path)
        if structure.source_sha256 != before[1]:
            return None, "Original XML changed during legacy reconciliation"
        if relationships or source["present_field_ids"]:
            preview = extract_relational_source(path, structure, source, recipe) if relationships else preview_xml_tabularization(
                path, structure, recipe["record_root_canonical_path"],
                source["present_field_ids"], rules=_rules_for(source, recipe["rules"]),
                max_rows=None, max_child_rows=None, max_output_rows=None,
                preserve_empty_elements=True, include_empty_leaf_fields=True,
            )
            if preview.main_table is None or preview.main_table.truncated or any(
                    table.truncated for table in preview.child_tables):
                return None, "Legacy reinspection did not produce a complete column inventory"
            source_columns = preview.main_table.columns
            children = preview.child_tables
        else:
            source_columns, children = (), ()
        register_collection_columns(source_columns, main, main_seen)
        for table in children:
            item = child.setdefault(table.name, {"headers": OrderedDict(), "seen": {}})
            register_collection_columns(table.columns, item["headers"], item["seen"], child=True)
        if _file_digest(path) != before:
            return None, "Original XML changed during legacy reconciliation"
    main_names = ["__source_file", "__source_row", *main_metadata(relationships), *main, COMMENTS]
    child_names = {name: ["__source_file", *([RECORD_ID, PARENT_ID] if relationships else []), *v["headers"], COMMENTS]
                   for name, v in child.items()}
    expected_children = {item["name"]: item["columns"] for item in manifest["child_datasets"]}
    if main_names != manifest["main_dataset"]["columns"] or child_names != expected_children:
        return None, "Legacy output headers cannot be reconciled exactly to verified source column identities"
    return build_xml_collection_column_lineage(
        main, {name: item["headers"] for name, item in child.items()}
    ), ""


def _table_records(lineage: Any, bundle: Any) -> list[tuple[str, str, str, list[dict[str, Any]], list[str]]]:
    if not isinstance(lineage, dict) or lineage.get("schema") != COLUMN_LINEAGE_SCHEMA:
        raise XMLCollectionMappingError("invalid producer column-lineage schema")
    if not isinstance(lineage.get("main"), list) or not isinstance(lineage.get("children"), list):
        raise XMLCollectionMappingError("invalid producer column-lineage sections")
    children = bundle.observations["children"]
    declared = lineage["children"]
    if len(children) != len(declared):
        raise XMLCollectionMappingError("child table count disagrees with producer mapping")
    rows = [("main", "", bundle.observations["main"]["path"],
             lineage["main"], bundle.observations["main"]["columns"])]
    for meta, entry in zip(children, declared):
        if not isinstance(entry, dict) or entry.get("name") != meta["name"] or not isinstance(entry.get("columns"), list):
            raise XMLCollectionMappingError("child table identity disagrees with producer mapping")
        rows.append(("child", meta["name"], meta["path"], entry["columns"], meta["columns"]))
    return rows


def _validate_records(lineage: Any, bundle: Any, fields: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    mappings: list[dict[str, Any]] = []
    topology = bundle.structure["topology"]
    top_ids = {n["id"] for n in topology["nodes"]} if topology is not None else None
    for role, name, path, records, columns in _table_records(lineage, bundle):
        seen: set[str] = set()
        for item in records:
            if not isinstance(item, dict):
                raise XMLCollectionMappingError("column lineage entry must be a record")
            col, strategy = item.get("column"), item.get("strategy")
            branch = item.get("branch_canonical_path")
            fids = item.get("field_ids")
            paths = item.get("source_element_canonical_paths")
            if (not isinstance(col, str) or not col or col in seen or
                    strategy not in _SUPPORTED_STRATEGIES or
                    (branch is not None and (not isinstance(branch, str) or not branch.startswith("/"))) or
                    not isinstance(fids, list) or not isinstance(paths, list) or
                    len(set(fids)) != len(fids) or any(not isinstance(fid, str) or fid not in fields for fid in fids) or
                    any(not isinstance(p, str) or not p.startswith("/") for p in paths)):
                raise XMLCollectionMappingError("invalid or unknown canonical column lineage identity")
            seen.add(col)
            if strategy == "link":
                if role != "child" or col != "__parent_record" or fids or paths:
                    raise XMLCollectionMappingError("invalid child-record linkage column")
            elif not fids:
                raise XMLCollectionMappingError("measured lineage column is missing canonical field identities")
            if set(paths) != {fields[fid]["source_element_canonical_path"] for fid in fids}:
                raise XMLCollectionMappingError("column source paths contradict canonical field identities")
            if col not in columns:
                raise XMLCollectionMappingError("column identity does not match the verified output table")
            node_ids = [fid if fields[fid]["kind"] == "attribute" else
                        fields[fid]["source_element_canonical_path"] for fid in fids]
            node_ids = list(dict.fromkeys(node_ids))
            if top_ids is not None and any(node not in top_ids for node in node_ids):
                raise XMLCollectionMappingError("mapped XML node absent from verified original topology")
            if strategy == "link":
                semantics = "parent_record_link_not_observation"
            elif strategy == "direct" and len(fids) == 1:
                semantics = "extracted_scalar"
            elif strategy == "separate_table":
                # Child cells can contain lists from nested repeats, and child
                # rows do not share the main-table observation unit.
                semantics = "child_occurrence_value_requires_scalar_check"
            elif strategy == "explode_rows":
                semantics = "exploded_record_repeated_rows_not_independent"
            elif strategy in _REDUCED:
                semantics = "reduced_or_transformed_occurrences"
            else:
                semantics = "derived_composite_or_nested"
            mappings.append({
                "table_role": role, "table_name": name or None,
                "table_path": path, "column": col,
                "strategy": strategy, "repeated_branch_canonical_path": branch,
                "field_ids": fids, "node_ids": node_ids,
                "observation_semantics": semantics,
                "atomic_direct_binding": semantics == "extracted_scalar",
                "source_membership_verified": top_ids is not None,
                "null_reason_column": COMMENTS, "missingness_policy": "producer_encoded",
            })
        reserved = {"__source_file", COMMENTS}
        if bundle.observations.get("relationships"):
            reserved.update(METADATA)
        if role == "main":
            reserved.add("__source_row")
        required = set(columns) - reserved
        if required != seen:
            raise XMLCollectionMappingError("producer mappings do not cover exact verified table columns")
    return tuple(mappings)


def resolve_xml_collection_column_mappings(
    project_root: str | Path, *, artifact_id: str | None = None,
    primary_path: str | None = None, inspect_sources: bool = False,
) -> XMLCollectionColumnMappingReport:
    """Resolve exact read-only bindings; never infer XML paths from CSV labels.

    New producer manifests carry lineage; old manifests require fully verified,
    complete source replay. No hierarchy is invented if originals are missing.
    Output is mapping/provenance only, not an automatic HIA statistical run.
    """
    project = _root(project_root)
    bundle = resolve_xml_collection_analysis_bundle(
        project, artifact_id=artifact_id, primary_path=primary_path,
        inspect_sources=inspect_sources,
    )
    manifest, _, digest = _json_document(project, bundle.artifact["primary_path"])
    manifest_file = next(file for file in bundle.artifact["files"]
                         if file["path"] == bundle.artifact["primary_path"])
    if digest != manifest_file["sha256"]:
        raise XMLCollectionMappingError("collection manifest changed during binding resolution")
    fields = {field["field_id"]: field for field in bundle.structure["recorded_canonical_fields"]}
    if len(fields) != len(bundle.structure["recorded_canonical_fields"]):
        raise XMLCollectionMappingError("duplicate canonical field identity")
    evidence = "producer_recorded"
    lineage = manifest.get("column_lineage")
    warning: list[str] = []
    if lineage is None:
        evidence = "legacy_verified_source_replay"
        try:
            lineage, reason = _legacy_lineage(project, bundle, manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            lineage, reason = None, "Legacy source replay unavailable: " + type(exc).__name__
        if lineage is None:
            warning.append(reason)
    mappings = _validate_records(lineage, bundle, fields) if lineage is not None else ()
    metadata = METADATA if manifest.get("relationships") else frozenset()
    all_columns = [("main", bundle.observations["main"]["path"], c)
                   for c in bundle.observations["main"]["columns"] if c not in
                   {"__source_file", "__source_row", COMMENTS, *metadata}]
    for child in bundle.observations["children"]:
        all_columns.extend(("child", child["path"], c) for c in child["columns"] if c not in
                           {"__source_file", COMMENTS, "__parent_record", *metadata})
    identified = {(m["table_role"], m["table_path"], m["column"]) for m in mappings}
    missing = tuple({"table_role": role, "table_path": path, "column": column}
                    for role, path, column in all_columns if (role, path, column) not in identified)
    mapped_ids = {fid for item in mappings for fid in item["field_ids"]}
    unmapped_fields = tuple(sorted(set(fields) - mapped_ids))
    status = ("verified" if not missing and lineage is not None else
              "partially_mapped" if mappings else "mapping_unavailable")
    if missing:
        warning.append("Output columns without certified source identities are not eligible for automatic HIA bindings")
    if any(not item["atomic_direct_binding"] and item["strategy"] != "link" for item in mappings):
        warning.append("Reduced, exploded or derived columns require explicit observation-unit/estimator decisions")
    warning.append("XML structure and row linkage never imply conditional independence")
    return XMLCollectionColumnMappingReport(
        artifact_id=bundle.artifact["artifact_id"], status=status,
        evidence=evidence if lineage is not None else "unavailable",
        mappings=mappings, unmapped_columns=missing,
        unmapped_field_ids=unmapped_fields, warnings=tuple(warning),
        source_topology_status=bundle.structure["status"],
    )
