"""IAW-05: C5/C7 export identity remains exact through column mapping."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ml_lab.artifacts import (
    MAPPING_SCHEMA, XMLCollectionMappingError, XMLCollectionBundleError,
    resolve_xml_collection_column_mappings,
)
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_similarity import compare_xml_collection


MANIFEST = "analysis/data/xml_collection.csv.collection.json"


def collection(project: Path, *, child=False, scaled=False, namespaces=False) -> Path:
    root = project / "inputs"
    root.mkdir(parents=True)
    for i in range(4):
        extra = "<tag>x</tag><tag>y</tag>" if i < 3 else ""
        if namespaces:
            payload = (f'<r:records xmlns:r="urn:r" xmlns:t="urn:t">'
                       f'<r:record code="{i}"><t:name>N{i}</t:name></r:record></r:records>')
        else:
            payload = (f'<records><record code="{i}"><name>N{i}</name>'
                       f'{extra}</record></records>')
        (root / f"source{i}.xml").write_text(payload, encoding="utf-8")
    inv = inventory_xml_collection(root)
    names = [f"source{i}.xml" for i in range(4)]
    if namespaces:
        root_id = "/{urn:r}records/{urn:r}record"
        fields = ["text:/{urn:r}records/{urn:r}record/{urn:t}name"]
        rules = []
    else:
        root_id = "/records/record"
        fields = ["attribute:/records/record@code", "text:/records/record/name", "text:/records/record/tag"]
        rules = ([{"branch_canonical_path": "/records/record/tag", "strategy": "separate_table",
                   "separate_table_name": "tags"}] if child else
                 [{"branch_canonical_path": "/records/record/tag", "strategy": "join", "join_delimiter": "|"}])
    recipe = build_xml_collection_recipe(
        inv, compare_xml_collection(inv), names, root_id, fields,
        acknowledge_variants=True, allow_missing_fields=True, rules=rules,
    )
    assert recipe["status"] == "ready_for_collection_preview"
    target = project / "analysis/data/xml_collection.csv"
    target.parent.mkdir(parents=True)
    (materialize_xml_collection_scaled if scaled else materialize_xml_collection)(
        recipe, target, confirm=True, artifact_project_root=project,
    )
    return target


def report(project: Path, **kwargs):
    return resolve_xml_collection_column_mappings(project, primary_path=MANIFEST, **kwargs)


def test_new_manifest_producer_lineage_maps_attribute_and_text_without_header_guess(tmp_path):
    target = collection(tmp_path)
    manifest = json.loads(Path(str(target) + ".collection.json").read_text())
    assert manifest["column_lineage"]["schema"] == "ml-lab.xml-collection-column-lineage@1"
    resolved = report(tmp_path, inspect_sources=True)
    assert resolved.status == "verified"
    assert resolved.evidence == "producer_recorded"
    assert resolved.source_topology_status == "verified_complete"
    fields = {fid: entry for entry in resolved.mappings for fid in entry["field_ids"]}
    assert fields["attribute:/records/record@code"]["node_ids"] == ["attribute:/records/record@code"]
    assert fields["text:/records/record/name"]["node_ids"] == ["/records/record/name"]
    assert fields["text:/records/record/tag"]["observation_semantics"] == "reduced_or_transformed_occurrences"
    assert fields["text:/records/record/tag"]["atomic_direct_binding"] is False
    assert any(e["null_reason_column"] == "Comments" for e in resolved.mappings)
    assert not resolved.unmapped_columns
    assert resolved.to_dict()["schema"] == MAPPING_SCHEMA
    json.dumps(resolved.to_dict(), allow_nan=False)


def test_child_table_identity_is_not_silently_joined_into_main(tmp_path):
    collection(tmp_path, child=True)
    resolved = report(tmp_path, inspect_sources=True)
    assert resolved.status == "verified"
    child = [m for m in resolved.mappings if m["table_role"] == "child"]
    assert child
    assert {m["strategy"] for m in child} == {"separate_table", "link"}
    assert any(m["column"] == "__parent_record" and
               m["observation_semantics"] == "parent_record_link_not_observation" for m in child)
    assert any(m["field_ids"] == ["text:/records/record/tag"] and
               m["observation_semantics"] == "child_occurrence_value_requires_scalar_check" and
               not m["atomic_direct_binding"] for m in child)
    assert all(m["table_path"] != resolved.mappings[0]["table_path"] for m in child)


def test_c7_scaled_export_captures_same_explicit_column_lineage(tmp_path):
    collection(tmp_path, child=True, scaled=True)
    resolved = report(tmp_path, inspect_sources=True)
    assert resolved.status == "verified"
    assert any(m["table_role"] == "child" for m in resolved.mappings)
    assert any(m["field_ids"] == ["attribute:/records/record@code"] for m in resolved.mappings)


def test_old_manifest_reconciles_only_with_all_original_source_fingerprints(tmp_path):
    target = collection(tmp_path, child=True)
    manifest_path = Path(str(target) + ".collection.json")
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("column_lineage")
    # Reproduce an authentic pre-IAW-05 export with matching C6 provenance:
    from ml_lab.data.xml_collection_provenance import make_collection_event
    from ml_lab.data.xml_collection_provenance import provenance_path
    import hashlib
    prov = provenance_path(target)
    manifest["provenance"] = {"status": "not_recorded"}
    event = make_collection_event(manifest)
    prov.write_text(json.dumps(event, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    manifest["provenance"] = {"status": "recorded", "schema": event["schema"],
                              "path": str(prov), "event_id": event["event_id"],
                              "sha256": hashlib.sha256(prov.read_bytes()).hexdigest()}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    unavailable = report(tmp_path)
    assert unavailable.status == "mapping_unavailable"
    assert unavailable.evidence == "unavailable"
    reconciled = report(tmp_path, inspect_sources=True)
    assert reconciled.status == "verified"
    assert reconciled.evidence == "legacy_verified_source_replay"
    (tmp_path / "inputs/source3.xml").unlink()
    partial = report(tmp_path, inspect_sources=True)
    assert partial.status == "mapping_unavailable"
    assert not partial.mappings
    assert partial.unmapped_columns


def test_source_relocation_preserves_published_mapping_without_claiming_verified_tree(tmp_path):
    old = tmp_path / "original"
    old.mkdir()
    collection(old)
    new = tmp_path / "relocated"
    shutil.copytree(old / "analysis", new / "analysis")
    resolved = report(new, inspect_sources=True)
    assert resolved.status == "verified"
    assert resolved.source_topology_status == "recorded_fields_only"
    assert resolved.mappings
    assert all(not item["source_membership_verified"] for item in resolved.mappings)


def test_changed_main_table_blocks_column_mapping(tmp_path):
    target = collection(tmp_path)
    target.write_text(target.read_text() + "bad,bad\n")
    with pytest.raises(XMLCollectionBundleError, match="integrity failed"):
        report(tmp_path)


def test_repairing_label_only_without_changing_recorded_identity_is_rejected(tmp_path):
    target = collection(tmp_path)
    manifest = Path(str(target) + ".collection.json")
    content = json.loads(manifest.read_text())
    content["column_lineage"]["main"][0]["field_ids"] = ["text:/records/record/tag"]
    manifest.write_text(json.dumps(content, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    with pytest.raises(XMLCollectionBundleError, match="C6 provenance column identities differ"):
        report(tmp_path)


def test_source_namespaces_do_not_change_canonical_mapping_ids(tmp_path):
    collection(tmp_path, namespaces=True)
    mapping = report(tmp_path, inspect_sources=True)
    assert mapping.status == "verified"
    assert any(x["node_ids"] == ["/{urn:r}records/{urn:r}record/{urn:t}name"]
               for x in mapping.mappings)
