"""XML-C4: structural validation of a shared extraction recipe across reviewed sources.

Read-only: this module does not extract values, write CSV files, or authorize merging.
It delegates every source's record/field/rule semantics to the existing single-file
XML machinery. Structural similarity is not a substitute for this validation.
"""
from __future__ import annotations

import json
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .xml_collection import XmlCollectionInventory
from .xml_collection_review import _comparison_record, review_xml_collection
from .xml_ingest import inspect_xml_structure
from .xml_null_provenance import catalog_xml_null_fields
from .xml_rules import build_xml_collection_plan
from .xml_selection import build_xml_record_selection


class XmlCollectionRecipeError(ValueError):
    """Raised when a collection recipe request is malformed or sources have changed."""


def _review_sources(inventory: XmlCollectionInventory, similarity: Mapping[str, Any],
                    selected_paths: Iterable[str], acknowledge_variants: bool,
                    *, max_source_bytes: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
    similarity = _comparison_record(similarity)
    if similarity.get("root_path") != inventory.root_path:
        raise XmlCollectionRecipeError("similarity report is for a different XML directory")
    review = review_xml_collection(similarity, selected_paths, acknowledge_variants=acknowledge_variants)
    if review["status"] != "ready_for_recipe_design":
        raise XmlCollectionRecipeError("collection review is blocked: " + "; ".join(review["blocking_reasons"]))
    inventory_items = {item.relative_path: item for item in inventory.files}
    similarity_items = {item["relative_path"]: item for item in similarity["sources"]}
    root = Path(inventory.root_path).expanduser().resolve(strict=True)
    artifacts: dict[str, Any] = {}
    for selection in review["selected"]:
        rel = selection["relative_path"]
        item = inventory_items.get(rel)
        evidence = similarity_items.get(rel)
        if item is None or evidence is None or item.status != "parsed" or evidence.get("status") not in {"analyzed", "compared"}:
            raise XmlCollectionRecipeError(f"missing inspected source evidence: {rel}")
        if not item.sha256 or evidence.get("source_fingerprint") != f"sha256:{item.sha256}":
            raise XmlCollectionRecipeError(f"inventory and similarity fingerprint disagree: {rel}")
        path = Path(item.path)
        # Explicitly reject symlinks and source substitution after inventory.
        if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
            raise XmlCollectionRecipeError(f"XML source is not a regular, non-symlink file: {rel}")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or resolved.relative_to(root).as_posix() != rel:
            raise XmlCollectionRecipeError(f"XML source path changed or escaped directory: {rel}")
        artifact = inspect_xml_structure(resolved, max_source_bytes=max_source_bytes)
        if artifact.source_sha256 != item.sha256:
            raise XmlCollectionRecipeError(f"XML source changed since inventory: {rel}")
        artifacts[rel] = artifact
    return review, artifacts


def inspect_xml_collection_recipe(
    inventory: XmlCollectionInventory, similarity: Mapping[str, Any],
    selected_paths: Iterable[str], *, acknowledge_variants: bool = False,
    record_root_canonical_path: str | None = None,
    max_source_bytes: int | None = None,
) -> dict[str, Any]:
    """List record roots shared by reviewed sources and candidate fields at a chosen root.

    Caller must regenerate C1/C2 from current sources. No source values are extracted.
    """
    _, artifacts = _review_sources(inventory, similarity, selected_paths,
                                   acknowledge_variants, max_source_bytes=max_source_bytes)
    return _catalog_from_artifacts(inventory, artifacts, record_root_canonical_path,
                                   acknowledge_variants=acknowledge_variants)


def _has_strict_ancestor(path: str, paths: set[str]) -> bool:
    # Canonical segments escape embedded slashes (including namespace URIs).
    parent = path.rpartition("/")[0]
    while parent:
        if parent in paths:
            return True
        parent = parent.rpartition("/")[0]
    return False


def _catalog_from_artifacts(inventory: XmlCollectionInventory, artifacts: Mapping[str, Any],
                            record_root_canonical_path: str | None, *,
                            acknowledge_variants: bool) -> dict[str, Any]:
    all_profiles = [{p.canonical_path: p for p in art.element_profiles} for art in artifacts.values()]
    shared_roots = set.intersection(*(set(x) for x in all_profiles))
    # Compare canonical field identities against the complete extractable union,
    # not just candidate scores or an arbitrary fraction of the largest root.
    document_fields: set[str] = set()
    repeated_paths = {p.canonical_path for profiles in all_profiles
                      for p in profiles.values() if p.repeated}
    for artifact in artifacts.values():
        document_root = min(artifact.element_profiles, key=lambda profile: profile.depth)
        document_fields.update(field.field_id for field in build_xml_record_selection(
            artifact, document_root.canonical_path, include_empty_leaf_fields=True).fields)
    options = []
    for path in shared_roots:
        profiles = [profiles[path] for profiles in all_profiles]
        field_ids: set[str] = set()
        for artifact in artifacts.values():
            field_ids.update(field.field_id for field in build_xml_record_selection(artifact, path, include_empty_leaf_fields=True).fields)
        options.append({
            "canonical_path": path,
            "display_path": profiles[0].path,
            "min_records": min(p.occurrence_count for p in profiles),
            "candidate_score": round(sum(p.record_candidate_score for p in profiles) / len(profiles), 4),
            "field_count": len(field_ids),
            "covers_all_fields": field_ids == document_fields,
            # A nested root would erase the outer population, including parents
            # that have no occurrences of this child. Manual selection is exempt.
            "inside_repeated_population": _has_strict_ancestor(path, repeated_paths),
        })
    options.sort(key=lambda row: (-row["candidate_score"], -row["min_records"], row["canonical_path"]))
    chosen = (record_root_canonical_path or "").strip()
    if chosen and chosen not in shared_roots:
        raise XmlCollectionRecipeError("record root must exist in every selected XML source")

    selected = tuple(artifacts)
    catalog: dict[str, dict[str, Any]] = {}
    if chosen:
        for rel, artifact in artifacts.items():
            for field in build_xml_record_selection(artifact, chosen, include_empty_leaf_fields=True).fields:
                entry = catalog.setdefault(field.field_id, {
                    "field_id": field.field_id, "relative_path": field.relative_path,
                    "kind": field.kind, "canonical_path": field.canonical_path,
                    "present_in": [], "repeated_in": [], "optional_in": [],
                })
                entry["present_in"].append(rel)
                if field.repeated:
                    entry["repeated_in"].append(rel)
                if field.optional:
                    entry["optional_in"].append(rel)
    fields = []
    for field in sorted(catalog.values(), key=lambda row: row["field_id"]):
        field["missing_in"] = [rel for rel in selected if rel not in field["present_in"]]
        fields.append(field)
    return {
        "schema": "ml-lab.xml-collection-field-catalog@1",
        "root_path": inventory.root_path,
        "selected_sources": list(selected),
        "source_fingerprints": {rel: f"sha256:{art.source_sha256}" for rel, art in artifacts.items()},
        "acknowledge_variants": bool(acknowledge_variants),
        "record_root_options": options,
        "full_group_field_count": len(document_fields),
        "record_root_canonical_path": chosen or None,
        "fields": fields,
        "notes": ["Record root must be present in every source.",
                  "Fields absent from some sources are null-aligned by default (strict mode is optional).",
                  "Value-level extraction, preview, and CSV export belong to XML-C5."],
    }


def build_xml_collection_recipe(
    inventory: XmlCollectionInventory, similarity: Mapping[str, Any],
    selected_paths: Iterable[str], record_root_canonical_path: str,
    selected_field_ids: Iterable[str], *, acknowledge_variants: bool = False,
    allow_missing_fields: bool = True,
    rules: Iterable[Mapping[str, Any]] | None = None,
    prune_unused_rules: bool = False,
    max_source_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate one shared root/field/rule plan against every selected XML source.

    Returns a diagnostic record even when fields or rules fail validation; a bad
    source review or stale source raises instead. Output is never merge approval.
    """
    _, artifacts = _review_sources(inventory, similarity, selected_paths,
                                   acknowledge_variants, max_source_bytes=max_source_bytes)
    catalog = _catalog_from_artifacts(inventory, artifacts, record_root_canonical_path,
                                      acknowledge_variants=acknowledge_variants)
    root = catalog["record_root_canonical_path"]
    if not root:
        raise XmlCollectionRecipeError("select a shared record root")
    identifiers = [str(value) for value in selected_field_ids]
    if len(set(identifiers)) != len(identifiers):
        raise XmlCollectionRecipeError("duplicate field IDs in shared recipe")
    field_catalog = {row["field_id"]: row for row in catalog["fields"]}
    unknown = [field_id for field_id in identifiers if field_id not in field_catalog]
    if unknown:
        raise XmlCollectionRecipeError("unknown field IDs for shared record root: " + ", ".join(unknown[:5]))
    rule_map: dict[str, Mapping[str, Any]] = {}
    for rule in rules or ():
        if not isinstance(rule, Mapping):
            raise XmlCollectionRecipeError("repeated-branch rule must be an object")
        branch = str(rule.get("branch_canonical_path", ""))
        if not branch or branch in rule_map:
            raise XmlCollectionRecipeError("repeated-branch rule path must be unique and nonempty")
        rule_map[branch] = rule
    blocks: list[str] = []
    warnings: list[str] = []
    if not identifiers:
        blocks.append("Select at least one scalar field.")
    per_source: list[dict[str, Any]] = []
    required_branches: set[str] = set()
    all_sources = catalog["selected_sources"]
    # Re-evaluate each source's existing single-file plan, never inventing a
    # shared branch from path similarity alone.
    for rel in all_sources:
        artifact = artifacts[rel]
        source_fields = {field.field_id: field for field in build_xml_record_selection(artifact, root, include_empty_leaf_fields=True).fields}
        present = [field_id for field_id in identifiers if field_id in source_fields]
        missing = [field_id for field_id in identifiers if field_id not in source_fields]
        if missing and not allow_missing_fields:
            blocks.append(f"{rel}: {len(missing)} selected field(s) absent; explicitly allow missing fields.")
        # When no selected field exists in this *particular* source, its
        # verified record roots still yield all-null rows. Do not invent a
        # repeated-branch plan or reject the source just for missing paths.
        active_branches: set[str] = set()
        issues: list[dict[str, Any]] = []
        source_ready = True
        if present:
            preliminary = build_xml_collection_plan(artifact, root, present, include_empty_leaf_fields=True)
            active_branches = {branch.canonical_path for branch in preliminary.repeated_branches}
            required_branches.update(active_branches)
            # Repetition is a collection-wide rule, not a property of each
            # individual source. A singleton occurrence must use the same
            # strategy as a repeated occurrence in another reviewed source.
            declared = {branch for branch in rule_map if branch != root and any(
                source_fields[fid].source_element_canonical_path == branch or
                source_fields[fid].source_element_canonical_path.startswith(branch + '/')
                for fid in present)}
            active_branches.update(declared)
            specific_rules = [rule_map[branch] for branch in sorted(active_branches & rule_map.keys())]
            plan = build_xml_collection_plan(artifact, root, present, rules=specific_rules,
                                             include_empty_leaf_fields=True,
                                             declared_repeated_paths=declared)
            for branch in plan.repeated_branches:
                if branch.rule is None or not branch.rule.valid:
                    issues.append({"branch": branch.canonical_path,
                                   "errors": list(branch.rule.errors) if branch.rule else ["Missing branch rule"]})
            if plan.unresolved_branch_count or plan.invalid_rule_count:
                blocks.append(f"{rel}: unresolved or invalid repeated-branch strategies.")
            source_ready = plan.ready_for_preview
            for warning in plan.warnings:
                if warning not in warnings:
                    warnings.append(warning)
        per_source.append({
            "relative_path": rel, "source_fingerprint": f"sha256:{artifact.source_sha256}",
            "record_root_occurrences": build_xml_record_selection(artifact, root).record_root_occurrence_count,
            "present_field_ids": present, "missing_field_ids": missing,
            "active_repeated_branches": sorted(active_branches), "rule_issues": issues,
            "ready_for_preview": source_ready,
        })
    for branch in sorted(set(rule_map) - required_branches):
        if prune_unused_rules:
            del rule_map[branch]
            warnings.append(f"Removed obsolete rule from working recipe: {branch}")
        else:
            blocks.append(f"Unused or unknown repeated-branch rule: {branch}")
    if any(field_catalog[fid]["missing_in"] for fid in identifiers):
        warnings.append("Missing fields will be materialized as null; field-level provenance is retained.")
    if any(field_catalog[fid]["repeated_in"] for fid in identifiers):
        warnings.append("Repeated-field value semantics must still be confirmed in XML-C5 previews.")
    # Use the canonical ML-UW-18 inventory rather than inferring missing-path
    # reasons from display labels or a flattened union path list.
    null_inventory = catalog_xml_null_fields(artifacts, root)
    canonical = {row["field_id"]: row for row in null_inventory["fields"]}
    unmapped = [fid for fid in identifiers if fid not in canonical]
    if unmapped:
        blocks.append("Selected fields lack canonical null provenance: " + ", ".join(unmapped[:5]))
    null_alignment = {
        "schema": "ml-lab.xml-null-alignment@1",
        "policy": "missing_as_null" if allow_missing_fields else "reject_missing",
        "field_inventory_schema": null_inventory["schema"],
        "record_root_canonical_path": root,
        "fields": [
            {"field_id": fid, "column_key": fid,
             "kind": canonical[fid]["kind"],
             "canonical_path": canonical[fid]["canonical_path"],
             "source_element_canonical_path": canonical[fid]["source_element_canonical_path"],
             "attribute_qname": canonical[fid]["attribute_qname"],
             "present_in": list(canonical[fid]["present_in"]),
             "optional_in": list(canonical[fid]["optional_in"]),
             "missing_in": list(canonical[fid]["missing_in"]),
             "absence_reason_by_source": {
                 rel: ("attribute_absent"
                       if canonical[fid]["kind"] == "attribute" and
                       canonical[fid]["source_element_canonical_path"] in
                       {p.canonical_path for p in artifacts[rel].element_profiles}
                       else "path_absent")
                 for rel in canonical[fid]["missing_in"]
             }}
            for fid in identifiers if fid in canonical
        ],
        "notes": ["Null applies to absent fields; empty elements remain a separate condition.",
                  "Record-level conditions are observed separately; repeated values are not collapsed.",
                  "ML-UW-21 CSV/TSV exports include a Comments null-reason column and manifest-pinned null encoding."],
    }
    ready = not blocks
    return {
        "schema": "ml-lab.xml-collection-recipe@1",
        "extraction_semantics": "collection-wide-branch-rules@2",
        "catalog_schema": catalog["schema"],
        "root_path": catalog["root_path"],
        "selected_sources": per_source,
        "record_root_canonical_path": root,
        "selected_field_ids": identifiers,
        "field_alignment": [field_catalog[fid] for fid in identifiers],
        "allow_missing_fields": bool(allow_missing_fields),
        "null_alignment": null_alignment,
        "acknowledge_variants": bool(acknowledge_variants),
        "rules": [dict(rule_map[path]) for path in sorted(rule_map)],
        "required_repeated_branches": sorted(required_branches),
        "status": "ready_for_collection_preview" if ready else "blocked",
        "structural_recipe_validated": ready,
        "merge_authorized": False,
        "csv_generated": False,
        "blocking_reasons": blocks,
        "warnings": warnings,
        "notes": ["Only structural and repeated-branch configuration is validated.",
                  "Missing paths are allowed by default and preserve their canonical field identities.",
                  "XML-C5 must confirm actual value/type behavior and output schema before CSV export."],
    }


def prepare_full_xml_collection_recipe(
    inventory: XmlCollectionInventory, similarity: Mapping[str, Any],
    selected_paths: Iterable[str], *, max_source_bytes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare a conservative all-fields recipe for one compatible XML group.

    The helper keeps C2/C3 compatibility gates intact, automatically acknowledges
    reviewed structural variants, and chooses a shared logical root only if it
    covers every extractable field and does not bypass a repeated ancestor.
    Missing variant fields remain null-aligned. A broadened root or multi-level
    repeated hierarchy uses linked child tables; simple existing nested recipes
    retain ``keep_nested``. Callers still preview and explicitly
    confirm materialization through XML-C5/C7.
    """
    selected = list(dict.fromkeys(str(path) for path in selected_paths))
    if len(selected) < 2:
        raise XmlCollectionRecipeError("full-group extraction requires at least two XML sources")
    catalog = inspect_xml_collection_recipe(
        inventory, similarity, selected, acknowledge_variants=True,
        max_source_bytes=max_source_bytes,
    )
    options = catalog.get("record_root_options") or []
    if not options:
        raise XmlCollectionRecipeError("no shared record root is available for this XML group")

    report = _comparison_record(similarity)
    selected_set = set(selected)
    shared_candidates: set[str] = set()
    for group in report.get("groups", []):
        if set(group.get("members", [])) == selected_set:
            shared_candidates.update(group.get("shared_record_root_candidates", []))
            break

    def preferred_root(choices):
        candidate_options = [option for option in choices
                             if option["canonical_path"] in shared_candidates]
        if candidate_options:
            return max(candidate_options, key=lambda option: (
                float(option["candidate_score"]), int(option["min_records"]),
                int(option["field_count"]), option["canonical_path"].count("/"),
            ))
        return max(choices, key=lambda option: (
            int(option["min_records"]), float(option["candidate_score"]),
            int(option["field_count"]), option["canonical_path"].count("/"),
        ))

    if not catalog["full_group_field_count"]:
        raise XmlCollectionRecipeError("no extractable scalar fields were found in the XML group")
    eligible = [option for option in options if option["covers_all_fields"]
                and not option["inside_repeated_population"]]
    if not eligible:
        raise XmlCollectionRecipeError(
            "no shared record root covers all extractable fields without bypassing a repeated parent; "
            "revise the source group or use an explicit custom recipe"
        )
    chosen = preferred_root(eligible)
    preferred = preferred_root(options)
    broadened = chosen["canonical_path"] != preferred["canonical_path"]

    record_root = str(chosen["canonical_path"])
    catalog = inspect_xml_collection_recipe(
        inventory, similarity, selected, acknowledge_variants=True,
        record_root_canonical_path=record_root, max_source_bytes=max_source_bytes,
    )
    fields = [str(item["field_id"]) for item in catalog.get("fields", [])]
    # Recheck after the fresh source inspection; never authorize an incomplete
    # automatic recipe, even if the root ranking or catalog changes later.
    if not fields or len(fields) != catalog["full_group_field_count"] or not any(
            option["canonical_path"] == record_root and option["covers_all_fields"]
            and not option["inside_repeated_population"]
            for option in catalog["record_root_options"]):
        raise XmlCollectionRecipeError("automatic full-group field coverage could not be verified")

    provisional = build_xml_collection_recipe(
        inventory, similarity, selected, record_root, fields,
        acknowledge_variants=True, allow_missing_fields=True, rules=(),
        max_source_bytes=max_source_bytes,
    )
    branches = provisional["required_repeated_branches"]
    branch_paths = set(branches)
    recursive = any(_has_strict_ancestor(branch, branch_paths) for branch in branches)
    if broadened or recursive:
        # Explicit population keys preserve immediate parents and avoid joining
        # independent repeated siblings. Short deterministic names avoid path-
        # derived filename collisions; the manifest records each full path.
        rules = [{"branch_canonical_path": branch, "strategy": "separate_table",
                  "separate_table_name": f"population_{index}"}
                 for index, branch in enumerate(branches, 1)]
    else:
        rules = [{"branch_canonical_path": branch, "strategy": "keep_nested"}
                 for branch in branches]
    recipe = build_xml_collection_recipe(
        inventory, similarity, selected, record_root, fields,
        acknowledge_variants=True, allow_missing_fields=True, rules=rules,
        max_source_bytes=max_source_bytes,
    )
    if recipe.get("status") != "ready_for_collection_preview":
        raise XmlCollectionRecipeError(
            "automatic full-group recipe could not be validated: "
            + "; ".join(recipe.get("blocking_reasons", []))
        )
    return catalog, recipe


def save_xml_collection_recipe(recipe: Mapping[str, Any], destination: str | Path) -> Path:
    """Write a reviewed, structurally valid recipe JSON; never touch XML input."""
    if recipe.get("schema") != "ml-lab.xml-collection-recipe@1" or not recipe.get("structural_recipe_validated"):
        raise XmlCollectionRecipeError("only validated XML collection recipes may be exported")
    target = Path(destination).expanduser()
    if target.suffix.casefold() != ".json":
        target /= "xml_collection_recipe.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    """Run C4 collection recipe inspection from its standalone module entry point.

    This keeps CLI support without patching the central ml_lab.cli command tree.
    """
    import argparse

    from .xml_collection import inventory_xml_collection
    from .xml_similarity import compare_xml_collection

    parser = argparse.ArgumentParser(description="Inspect/validate shared XML recipe (no CSV export)")
    parser.add_argument("directory")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source", action="append", required=True, help="Repeat XML source path relative to directory")
    parser.add_argument("--record-root", help="Canonical XML record root shared by selected sources")
    parser.add_argument("--field", action="append", default=[], help="Repeat canonical XML field ID")
    parser.add_argument("--rules-json", help="JSON list of repeated-branch rules")
    parser.add_argument("--acknowledge-variants", action="store_true")
    parser.add_argument("--allow-missing-fields", action="store_true", default=True,
                        help="Default: materialize missing fields as null")
    parser.add_argument("--reject-missing-fields", action="store_false", dest="allow_missing_fields",
                        help="Strict opt-out: block recipes containing fields absent from any source")
    parser.add_argument("--min-shared-fraction", type=float, default=0.5)
    parser.add_argument("--max-files", type=int, default=None,
                        help="Explicit inventory source budget (default: 1000; no fixed C3/C4 80-file ceiling)")
    parser.add_argument("--inspect", action="store_true", help="Display shared root/field choices as JSON")
    parser.add_argument("--output", default="analysis/data/xml_collection_recipe.json")
    args = parser.parse_args(argv)
    inventory = inventory_xml_collection(args.directory, recursive=args.recursive, max_files=args.max_files)
    report = compare_xml_collection(inventory, min_shared_fraction=args.min_shared_fraction)
    if args.inspect:
        catalog = inspect_xml_collection_recipe(
            inventory, report, args.source, acknowledge_variants=args.acknowledge_variants,
            record_root_canonical_path=args.record_root,
        )
        print(json.dumps(catalog, indent=2, sort_keys=True))
        return 0
    if not args.record_root or not args.field:
        parser.error("recipe validation requires --record-root and at least one --field; use --inspect to discover options")
    rules: list[dict[str, Any]] = []
    if args.rules_json:
        value = json.loads(Path(args.rules_json).read_text(encoding="utf-8"))
        if not isinstance(value, list):
            parser.error("--rules-json must contain a JSON list")
        rules = value
    recipe = build_xml_collection_recipe(
        inventory, report, args.source, args.record_root, args.field,
        acknowledge_variants=args.acknowledge_variants,
        allow_missing_fields=args.allow_missing_fields,
        rules=rules,
    )
    if recipe["status"] != "ready_for_collection_preview":
        print(json.dumps(recipe, indent=2, sort_keys=True))
        return 2
    destination = save_xml_collection_recipe(recipe, args.output)
    print(f"Validated XML collection recipe written to: {destination}")
    print("Structural recipe only; no rows extracted or CSV generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
