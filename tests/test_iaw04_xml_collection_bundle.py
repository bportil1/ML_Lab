"""IAW-04: one compound collection, no fabricated structure or row independence."""
from pathlib import Path
import json
import shutil

import pytest

from ml_lab.artifacts import (
    BUNDLE_SCHEMA, UNION_SCHEMA, XMLCollectionBundleError,
    resolve_xml_collection_analysis_bundle,
)
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_similarity import compare_xml_collection


def make_collection(project: Path) -> Path:
    root = project / "inputs"
    root.mkdir(parents=True)
    for i in range(4):
        tag = "<quantity>5</quantity>" if i < 3 else ""
        (root / f"source{i}.xml").write_text(
            f'<records><record code="{i}"><name>N{i}</name>{tag}</record></records>',
            encoding="utf-8",
        )
    inventory = inventory_xml_collection(root)
    sources = [f"source{i}.xml" for i in range(4)]
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), sources, "/records/record",
        ["text:/records/record/name", "text:/records/record/quantity"],
        allow_missing_fields=True, acknowledge_variants=True,
    )
    assert recipe["status"] == "ready_for_collection_preview"
    table = project / "analysis/data/xml_collection.csv"
    table.parent.mkdir(parents=True)
    manifest = materialize_xml_collection(recipe, table, confirm=True, artifact_project_root=project)
    assert manifest["artifact_publication"]["status"] == "verified"
    return table


def resolve(project: Path, **kwargs):
    return resolve_xml_collection_analysis_bundle(
        project, primary_path="analysis/data/xml_collection.csv.collection.json", **kwargs)


def test_compound_four_xml_default_preserves_observations_without_faking_topology(tmp_path):
    make_collection(tmp_path)
    b = resolve(tmp_path)
    d = b.to_dict()
    assert d["schema"] == BUNDLE_SCHEMA
    assert d["verification"]["status"] == "verified"
    assert b.observations["main"]["row_count"] == 4
    assert b.observations["main"]["path"] == "analysis/data/xml_collection.csv"
    assert b.observations["main"]["node_column_mapping_status"] == "not_established"
    assert b.observations["independence_status"].startswith("not_assumed")
    assert b.structure["status"] == "not_inspected"
    assert b.structure["topology"] is None
    assert b.structure["record_root_canonical_path"] == "/records/record"
    assert {f["field_id"] for f in b.structure["recorded_canonical_fields"]} == {
        "text:/records/record/name", "text:/records/record/quantity"
    }
    assert len(b.sources) == 4
    assert sum(bool(s["missing_field_ids"]) for s in b.sources) == 1
    assert b.provenance["event_id"]
    assert b.capabilities["node_observation_mapping"] is False
    json.dumps(d, allow_nan=False)


def test_explicit_source_inspection_returns_full_original_namespace_safe_graph(tmp_path):
    make_collection(tmp_path)
    b = resolve(tmp_path, inspect_sources=True)
    assert b.structure["status"] == "verified_complete"
    assert b.capabilities["complete_original_topology"]
    graph = b.structure["topology"]
    assert graph["schema"] == UNION_SCHEMA
    assert len(graph["source_ids"]) == 4
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert nodes["/records/record/name"]["parent_id"] == "/records/record"
    assert nodes["/records/record/quantity"]["present_in"] == [
        "source0.xml", "source1.xml", "source2.xml"
    ]
    assert nodes["attribute:/records/record@code"]["parent_id"] == "/records/record"
    assert b.observations["main"]["node_column_mapping_status"] == "not_established"
    assert b.capabilities["hia_statistics_ready"] is False


def test_removed_source_yields_explicit_partial_graph_without_losing_verified_table(tmp_path):
    make_collection(tmp_path)
    (tmp_path / "inputs/source3.xml").unlink()
    b = resolve(tmp_path, inspect_sources=True)
    assert b.verification["status"] == "verified"
    assert b.structure["status"] == "verified_partial"
    assert b.capabilities["complete_original_topology"] is False
    assert b.structure["verified_structure_source_count"] == 3
    assert b.observations["main"]["row_count"] == 4
    assert b.sources[3]["structure_status"] == "missing"


def test_source_mutation_not_trusted_as_original_topology(tmp_path):
    make_collection(tmp_path)
    (tmp_path / "inputs/source2.xml").write_text("<records><fake/></records>")
    b = resolve(tmp_path, inspect_sources=True)
    assert b.sources[2]["structure_status"] == "changed"
    assert b.structure["status"] == "verified_partial"
    assert "source2.xml" not in b.structure["topology"]["source_ids"]


def test_changed_main_dataset_fails_closed(tmp_path):
    table = make_collection(tmp_path)
    table.write_text(table.read_text() + "extra,broken\n")
    with pytest.raises(XMLCollectionBundleError, match="integrity failed"):
        resolve(tmp_path)


def test_relocation_marks_topology_unavailable_and_keeps_compound_table_identity(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    make_collection(original)
    relocated = tmp_path / "relocated"
    shutil.copytree(original / "analysis", relocated / "analysis")
    b = resolve(relocated, inspect_sources=True)
    assert b.structure["status"] == "recorded_fields_only"
    assert b.observations["main"]["row_count"] == 4
    assert b.capabilities["complete_original_topology"] is False
    assert all(s["structure_status"] == "not_safely_project_local" for s in b.sources)


def test_explicit_artifact_id_and_type_safety(tmp_path):
    make_collection(tmp_path)
    b = resolve(tmp_path)
    other = resolve_xml_collection_analysis_bundle(tmp_path, artifact_id=b.artifact["artifact_id"])
    assert other.artifact == b.artifact
    with pytest.raises(ValueError, match="exactly one"):
        resolve_xml_collection_analysis_bundle(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_xml_collection_analysis_bundle(tmp_path, primary_path=b.artifact["primary_path"], artifact_id=b.artifact["artifact_id"])
    with pytest.raises(XMLCollectionBundleError, match="boolean"):
        resolve(tmp_path, inspect_sources="yes")


def test_symlinked_original_source_not_followed(tmp_path):
    make_collection(tmp_path)
    victim = tmp_path / "inputs/source0.xml"
    outside = tmp_path.parent / (tmp_path.name + "-source.xml")
    outside.write_bytes(victim.read_bytes())
    victim.unlink()
    victim.symlink_to(outside)
    try:
        b = resolve(tmp_path, inspect_sources=True)
        assert b.structure["status"] == "verified_partial"
        assert b.sources[0]["structure_status"] == "not_safely_project_local"
    finally:
        victim.unlink()
        outside.unlink()


def test_repeated_child_table_is_a_distinct_observation_population(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "a.xml").write_text(
        "<records><record><name>A</name><tag>x</tag><tag>y</tag></record></records>")
    (root / "b.xml").write_text(
        "<records><record><name>B</name><tag>z</tag></record></records>")
    inventory = inventory_xml_collection(root)
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), ["a.xml", "b.xml"],
        "/records/record", ["text:/records/record/name", "text:/records/record/tag"],
        allow_missing_fields=True, acknowledge_variants=True,
        rules=[{"branch_canonical_path": "/records/record/tag",
                "strategy": "separate_table", "separate_table_name": "tags"}],
    )
    assert recipe["status"] == "ready_for_collection_preview"
    output = tmp_path / "analysis/data/xml_collection.csv"
    output.parent.mkdir(parents=True)
    materialize_xml_collection(recipe, output, confirm=True)
    bundle = resolve(tmp_path, inspect_sources=True)
    assert bundle.structure["status"] == "verified_complete"
    assert bundle.observations["main"]["row_count"] == 2
    assert len(bundle.observations["children"]) == 1
    child = bundle.observations["children"][0]
    assert child["path"].endswith("xml_collection__tags.csv")
    assert child["row_count"] == json.loads(Path(str(output) + ".collection.json").read_text())["child_datasets"][0]["row_count"]
    assert child["observation_unit"] == "extracted_child_row"
    assert child["node_column_mapping_status"] == "not_established"
