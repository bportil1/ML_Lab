"""STN-06 patterns must be observed in source occurrences, never union paths."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network
from ml_lab.data.structured_test_patterns import build_test_patterns, request_test_patterns

NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": None}
FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"


class ObservedPatterns(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tests.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)
        self.reload()

    def reload(self):
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]

    def write(self, cells):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerows((str(i), json.dumps(cell)) for i, cell in enumerate(cells))
        self.reload()

    def request(self, mode, rules=None, **fields):
        return request_test_patterns(self.path, {
            "source": self.snapshot["source"], "column_id": self.column,
            "rules": [NESTED] if rules is None else rules, "mode": mode,
            "offset": 0, "limit": 20, **fields}, header_mode="present")

    def test_nested_full_subtrees_and_source_traces(self):
        result = self.request("subtrees")
        index = build_test_index(self.snapshot, self.column)
        self.assertEqual(result["graph_id"], build_dataset_test_network(index, [NESTED]).graph_id)
        self.assertEqual(result["summary"]["subtree_occurrences"], 12)
        roots = [p for p in result["items"] if p["root_label"] == '"000"']
        self.assertEqual(sorted(p["node_count"] for p in roots), [3, 3, 4])
        leaf = next(p for p in result["items"] if p["root_label"] == '"070"')
        self.assertEqual((leaf["node_count"], leaf["depth"], leaf["occurrence_count"], leaf["record_count"]),
                         (1, 0, 4, 3))
        trace = self.request("subtree_occurrences", pattern_id=leaf["pattern_id"], limit=2)
        self.assertEqual(trace["total"], 4)
        self.assertEqual(trace["next_offset"], 2)
        self.assertEqual([x["root"]["row_number"] for x in trace["items"]], [1, 2])
        root = next(p for p in roots if p["node_count"] == 4)
        members = self.request("subtree_members", pattern_id=root["pattern_id"], limit=2)
        self.assertEqual((members["total"], members["next_offset"]), (4, 2))
        rest = self.request("subtree_members", pattern_id=root["pattern_id"], offset=2, limit=2)
        self.assertEqual([m["relative_path"] for m in rest["items"]],
                         [["children", 0, "children", 0], ["children", 0, "children", 1]])

    def test_sequence_runs_split_at_gaps_and_never_cross_rows(self):
        def node(label):
            return {"@ID": label}
        self.write([[node("A"), node("B"), node("C"), {}, node("D"), node("E")],
                    [node("A"), node("B"), node("C")], [node("E"), node("F")],
                    [node("A"), node("B")]])
        result = self.request("sequences", [SEQUENCE])
        self.assertEqual(result["summary"]["sequence_occurrences"], 5)
        self.assertEqual(result["summary"]["subtree_patterns"], 0)
        first = result["items"][0]
        self.assertEqual([x["id_text"] for x in first["preview"]], ['"A"', '"B"', '"C"'])
        self.assertEqual((first["occurrence_count"], first["record_count"]), (2, 2))
        trace = self.request("sequence_occurrences", [SEQUENCE], pattern_id=first["pattern_id"])
        self.assertEqual([t["row_number"] for t in trace["items"]], [1, 2])
        self.assertEqual(trace["items"][0]["end"]["path"], [2])
        members = self.request("sequence_members", [SEQUENCE], pattern_id=first["pattern_id"], offset=1, limit=1)
        self.assertEqual(members["items"][0]["id_text"], '"B"')
        self.assertEqual(members["next_offset"], 2)
        self.assertNotIn(['"B"', '"C"'], [[x["id_text"] for x in p["preview"]] for p in result["items"]])

    def test_subtree_signature_preserves_field_order_and_context(self):
        def root(children):
            return {"@ID": "A", "children": children}
        b, c = {"@ID": "B"}, {"@ID": "C"}
        self.write([[root([b, c])], [root([b, c])], [root([c, b])],
                    [{"@ID": "A", "other": [b, c]}]])
        rules = [NESTED, {"kind": "nested", "field": "other"}]
        roots = [p for p in self.request("subtrees", rules)["items"] if p["root_label"] == '"A"']
        self.assertEqual(sorted(p["occurrence_count"] for p in roots), [1, 1, 2])
        repeated = next(p for p in roots if p["occurrence_count"] == 2)
        self.assertEqual(repeated["record_count"], 2)
        self.assertEqual(self.request("subtrees", list(reversed(rules)))["graph_id"],
                         self.request("subtrees", rules)["graph_id"])

    def test_union_edges_do_not_create_source_subtrees(self):
        self.write([[{"@ID": "A", "children": [{"@ID": "B"}]}],
                    [{"@ID": "B", "children": [{"@ID": "C"}]}]])
        roots = self.request("subtrees")["items"]
        self.assertFalse(any(p["node_count"] == 3 for p in roots))
        self.assertEqual(max(p["node_count"] for p in roots), 2)

    def test_named_sequences_do_not_merge_fields(self):
        self.write([[{"@ID": "P", "left": [{"@ID": "A"}, {"@ID": "B"}],
                      "right": [{"@ID": "A"}, {"@ID": "B"}]}]])
        rules = [{"kind": "sequence", "field": "left"}, {"kind": "sequence", "field": "right"}]
        items = self.request("sequences", rules)["items"]
        self.assertEqual({p["field"] for p in items}, {"left", "right"})
        self.assertEqual(len({p["pattern_id"] for p in items}), 2)

    def test_empty_rules_validation_pagination_and_changed_source(self):
        empty = self.request("summary", [])
        self.assertEqual(empty["summary"]["sequence_patterns"], 0)
        self.assertEqual(empty["summary"]["subtree_patterns"], 0)
        page = self.request("subtrees", limit=1)
        self.assertEqual(page["next_offset"], 1)
        with self.assertRaises(MatrixSourceError):
            self.request("subtree_occurrences", pattern_id="unknown")
        with self.assertRaises(MatrixSourceError):
            self.request("subtrees", offset=1000)
        with self.assertRaises(MatrixSourceError):
            self.request("summary", limit=0)
        with self.assertRaises(MatrixSourceError):
            self.request("summary", [{"kind": "nested", "field": "absent"}])
        self.path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("summary")


if __name__ == "__main__":
    unittest.main()
