"""Slash paths retain one source node per level and exact column identity."""
from pathlib import Path

from ml_lab.ui.header_hierarchy import detect_header_policy, header_topology


def test_relative_and_absolute_paths_have_segment_labels():
    for name in ("tests/prr", "/tests/prr"):
        policy = detect_header_policy([name])
        nodes, edges, bindings, _, _ = header_topology([name], table_name="main_matrix", policy="auto")
        by_id = {n["id"]: n for n in nodes}
        assert [n["label"] for n in nodes] == ["main_matrix", "tests", "prr"]
        assert edges[0]["source_id"] == "table"
        assert edges[0]["target_id"] == edges[1]["source_id"]
        assert by_id[bindings[0]["node_id"]]["label"] == "prr"
        assert bindings[0]["variable_id"] == name
        assert policy in ("absolute_slash", "paths:/")


def test_explicit_flat_interpretation_remains_available():
    nodes, _, _, _, _ = header_topology(["tests/prr"], table_name="table", policy="flat")
    assert [n["label"] for n in nodes] == ["table", "tests/prr"]
