"""STN-10: highlight source occurrences, not paths in the type union."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_patterns import build_test_patterns
from ml_lab.data.structured_test_motifs import build_test_motifs
from ml_lab.data.structured_test_match_graph import build_match_graph, request_test_match_graph

NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": None}


def node(name, **fields):
    return {"@ID": name, **fields}


class MatchGraph(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tests.csv"
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)

    def write(self, cells):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerows((str(i), json.dumps(cell)) for i, cell in enumerate(cells))
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]
        self.index = build_test_index(self.snapshot, self.column)

    def patterns(self, kind, rules):
        builder = build_test_patterns if kind in ("subtree", "sequence") else build_test_motifs
        return builder(self.index, rules, mode={"subtree": "subtrees", "sequence": "sequences",
                       "path": "paths", "fork": "forks"}[kind], min_rows=1) if builder is build_test_motifs else builder(
                           self.index, rules, mode={"subtree": "subtrees", "sequence": "sequences"}[kind])

    def test_exact_subtree_highlights_only_matching_branch(self):
        self.write([[node("A", children=[node("B", children=[node("C")]), node("B")])],
                    [node("A", children=[node("B")])]])
        patterns = self.patterns("subtree", [NESTED])["items"]
        pattern = next(p for p in patterns if p["root_label"] == '"B"' and p["node_count"] == 2)
        result = build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"])
        marked = [n for n in result["inspector"]["nodes"].values() if n["matched"]]
        self.assertEqual({tuple(n["path"]) for n in marked}, {(0, "children", 0), (0, "children", 0, "children", 0)})
        self.assertEqual((result["row_number"], result["matched_nodes"], result["matched_edges"]), (1, 2, 1))
        self.assertEqual(sum(e["matched"] for e in result["inspector"]["edges"].values()), 1)
        self.assertEqual(result["row_nodes"], 4)

    def test_path_fork_and_sequence_matches(self):
        self.write([[node("A", children=[node("B", children=[node("C")]), node("B")]), node("D")],
                    [node("A", children=[node("B", children=[node("C")]), node("B")]), node("D")]])
        for kind, rules, count_nodes, count_edges in [
                ("path", [NESTED], 3, 2), ("fork", [NESTED], 3, 2),
                ("sequence", [SEQUENCE], 2, 1)]:
            pattern = self.patterns(kind, rules)["items"][0]
            first = build_match_graph(self.index, rules, kind=kind, pattern_id=pattern["pattern_id"])
            second = build_match_graph(self.index, rules, kind=kind, pattern_id=pattern["pattern_id"], match_offset=1)
            self.assertEqual((first["matched_nodes"], first["matched_edges"]), (count_nodes, count_edges))
            self.assertEqual((first["row_number"], second["row_number"]), (1, 2))
            self.assertNotEqual(set(first["inspector"]["nodes"]), set(second["inspector"]["nodes"]))

    def test_multiple_matches_in_one_row_are_independent(self):
        self.write([[node("A", children=[node("B")]), node("A", children=[node("B")])]])
        pattern = next(p for p in self.patterns("subtree", [NESTED])["items"]
                       if p["root_label"] == '"A"')
        first = build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"])
        second = build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"], match_offset=1)
        def marked(result):
            return {uid for uid, item in result["inspector"]["nodes"].items() if item["matched"]}
        self.assertEqual(first["match_count"], 2)
        self.assertFalse(marked(first) & marked(second))

    def test_large_row_pages_cover_all_edges_and_prioritize_match(self):
        self.write([[node("A", children=[node("B") for _ in range(405)])]])
        pattern = next(p for p in self.patterns("subtree", [NESTED])["items"]
                       if p["root_label"] == '"A"')
        first = build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"])
        self.assertEqual(first["matched_nodes"], 406)
        self.assertGreater(first["page_count"], 1)
        edges, nodes = set(), set()
        for page in range(first["page_count"]):
            result = build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"], page=page)
            self.assertTrue(all(e["matched"] for e in result["inspector"]["edges"].values()))
            edges.update(result["inspector"]["edges"])
            nodes.update(result["inspector"]["nodes"])
        self.assertEqual((len(nodes), len(edges)), (406, 405))
        with self.assertRaises(MatrixSourceError):
            build_match_graph(self.index, [NESTED], kind="subtree", pattern_id=pattern["pattern_id"], page=100)

    def test_validation_and_source_revision(self):
        self.write([[node("A", children=[node("B")])]])
        pattern = next(p for p in self.patterns("subtree", [NESTED])["items"] if p["root_label"] == '"A"')
        payload = {"source": self.snapshot["source"], "column_id": self.column, "rules": [NESTED],
                   "kind": "subtree", "pattern_id": pattern["pattern_id"], "match_offset": 0, "page": 0}
        self.assertEqual(request_test_match_graph(self.path, payload, header_mode="present")["matched_nodes"], 2)
        for changes in ({"kind": "unknown"}, {"pattern_id": "unknown"}, {"match_offset": 1},
                        {"match_offset": True}, {"page": -1}):
            with self.assertRaises(MatrixSourceError):
                request_test_match_graph(self.path, {**payload, **changes}, header_mode="present")
        self.path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            request_test_match_graph(self.path, payload, header_mode="present")


if __name__ == "__main__":
    unittest.main()
