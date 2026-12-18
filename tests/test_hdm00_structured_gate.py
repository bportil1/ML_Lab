"""HDM-00 offline acceptance fixtures; no hierarchical DataMatrix is claimed yet."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest

from ml_lab.structured import StructuredContractError
from ml_lab.structured.adapters.json_data import JSONAdapter
from ml_lab.ui.structured_workbench import read_source
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_null_export import read_null_aware_collection_table
from ml_lab.data.xml_similarity import compare_xml_collection

FIXTURES = Path(__file__).parent / "fixtures" / "hdm00"


def _fixtures():
    expected = json.loads((FIXTURES / "expectations.json").read_text(encoding="utf-8"))
    source = FIXTURES / expected["source"]["path"]
    assert sha256(source.read_bytes()).hexdigest() == expected["source"]["sha256"]
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return expected, source, {row["record_id"]: row for row in rows}


def test_nested_cell_fixture_strict_json_mapping_and_future_subtree_oracles():
    manifest, _source, rows = _fixtures()
    for row_id, case in manifest["cases"].items():
        raw = rows[row_id]["program_events"]
        result = JSONAdapter().from_text(raw)
        assert result.lossless
        nodes = {n["id"]: n for n in result.object.nodes}
        assert nodes["#"]["kind"] == case["root_kind"]
        assert len([e for e in result.object.edges if e["source_id"] == "#"]) == case["child_count"]
        for pointer, expectation in case["node_checks"].items():
            node = nodes[pointer]
            assert node["kind"] == expectation["kind"], (row_id, pointer)
            if "label" in expectation:
                assert node["label"] == expectation["label"]
            if "value" in expectation:
                assert node["attributes"]["value"] == expectation["value"]
        # A fixture-level JSON Pointer oracle records the intended HDM-06
        # subtree result; it deliberately does not call a nonexistent API.
        parsed = json.loads(raw)
        for pointer, example in case.get("future_subtree_examples", {}).items():
            assert pointer in nodes
            subtree = parsed
            for escaped in pointer.split("/")[1:]:
                segment = escaped.replace("~1", "/").replace("~0", "~")
                subtree = subtree[int(segment)] if isinstance(subtree, list) else subtree[segment]
            assert isinstance(subtree, {"array": list, "object": dict}[example["kind"]])
            if "records" in example:
                assert len(subtree) == example["records"]
            if "value" in example:
                assert subtree == example["value"]
    events = json.loads(rows["r-events"]["program_events"])
    assert [row["attribute3"] for row in events] == ["eop0", "eop1", "eop2", "eop3"]
    assert [row["attribute6"] for row in events] == [["TEST Failed."]] * 3 + [["TEST passed."]]
    assert len(json.loads(rows["r-mixed"]["program_events"])) == 4
    assert "not_recorded" not in json.loads(rows["r-mixed"]["program_events"])[0]


def test_invalid_json_is_neither_repaired_nor_silently_coerced():
    manifest, _source, rows = _fixtures()
    for row_id, reason in manifest["strict_parse_failures"].items():
        raw = rows[row_id]["program_events"]
        with pytest.raises(StructuredContractError, match=reason):
            JSONAdapter().from_text(raw)
    assert rows["r-malformed"]["program_events"].startswith('[{')


def test_csv_intake_preserves_nested_payload_as_text_and_revision(tmp_path):
    manifest, source, rows = _fixtures()
    staged = tmp_path / "nested_cells.csv"
    staged.write_bytes(source.read_bytes())
    before = staged.read_bytes()
    object_, metadata = read_source(tmp_path, staged.name, "auto")
    assert metadata["detected_adapter"] == "tabular"
    assert len(object_.observations) == len(rows)
    actual = {r["values"]["record_id"]["value"]: r for r in object_.observations}
    for row_id, original in rows.items():
        assert actual[row_id]["values"]["program_events"]["value"] == original["program_events"]
    assert actual["r-blank"]["values"]["program_events"]["status"] == "empty"
    assert len(object_.nodes) == 4  # only the three root columns and their root
    assert metadata["rows"] == len(rows)
    assert staged.read_bytes() == before
    _same, reopened = read_source(tmp_path, staged.name, "auto", metadata["sha256"])
    assert reopened["sha256"] == metadata["sha256"]
    staged.write_bytes(before + b"r-added,null,value of a path-shaped header\n")
    with pytest.raises(StructuredContractError, match="changed"):
        read_source(tmp_path, staged.name, "auto", metadata["sha256"])
    assert manifest["header_only_path"] in rows["r-events"]


def test_verified_xml_parent_child_tables_baseline(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("a.xml", "b.xml"):
        (source / name).write_bytes((FIXTURES / "xml" / name).read_bytes())
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    inventory = inventory_xml_collection(source)
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), ["a.xml", "b.xml"],
        "/rows/item", ["text:/rows/item/name", "text:/rows/item/tag"],
        allow_missing_fields=True, acknowledge_variants=True,
        rules=[{"branch_canonical_path": "/rows/item/tag", "strategy": "separate_table",
                "separate_table_name": "tags"}],
    )
    assert recipe["status"] == "ready_for_collection_preview"
    out = tmp_path / "analysis" / "data" / "collection.csv"
    out.parent.mkdir(parents=True)
    manifest = materialize_xml_collection(recipe, out, confirm=True, artifact_project_root=tmp_path)
    manifest_path = Path(str(out) + ".collection.json")
    main = read_null_aware_collection_table(out)
    child = read_null_aware_collection_table(manifest["child_datasets"][0]["path"], manifest=manifest_path)
    assert [r["name"] for r in main] == ["A", "B", "C"]
    assert [r["tag"] for r in child] == ["x", "y", "z"]
    by_name = {r["name"]: r["__source_record_id"] for r in main}
    assert [r["__source_parent_id"] for r in child] == [by_name["A"], by_name["A"], by_name["B"]]
    assert len({r["__source_record_id"] for r in child}) == 3
    assert by_name["C"] not in {r["__source_parent_id"] for r in child}
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert manifest["relationships"]["children"][0]["parent_table"] == "main"


def test_wide_and_reasonably_deep_json_have_no_small_default_adapter_limit():
    wide = {f"field_{i}": i for i in range(1200)}
    assert len(JSONAdapter().adapt(wide).object.nodes) == 1201
    nested = {"leaf": 1}
    for i in range(120):
        nested = {f"level{i}": nested}
    result = JSONAdapter().adapt(nested)
    assert len(result.object.nodes) == 122
