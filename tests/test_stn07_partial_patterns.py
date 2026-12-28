"""STN-07: partial motifs retain actual source occurrence evidence."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network
from ml_lab.data.structured_test_motifs import request_test_motifs

NESTED = {"kind": "nested", "field": "children"}
OTHER = {"kind": "nested", "field": "other"}


def node(name, **fields):
    return {"@ID": name, **fields}


class PartialPatterns(unittest.TestCase):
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

    def request(self, mode, rules=None, **fields):
        return request_test_motifs(self.path, {
            "source": self.snapshot["source"], "column_id": self.column,
            "rules": [NESTED] if rules is None else rules, "mode": mode,
            "min_rows": 2, "offset": 0, "limit": 20, **fields}, header_mode="present")

    def test_partial_paths_recur_in_different_complete_trees(self):
        self.write([[node("A", children=[node("B", children=[node("C"), node("D")])])],
                    [node("A", children=[node("B", children=[node("C")])])]])
        result = self.request("paths")
        self.assertEqual(len(result["items"]), 1)
        path = result["items"][0]
        self.assertEqual((path["node_count"], path["occurrence_count"], path["record_count"]), (3, 2, 2))
        members = self.request("path_members", pattern_id=path["pattern_id"], offset=1, limit=1)
        self.assertEqual(members["items"][0]["id_text"], '"B"')
        self.assertEqual(members["next_offset"], 2)
        trace = self.request("path_occurrences", pattern_id=path["pattern_id"])
        self.assertEqual([x["row_number"] for x in trace["items"]], [1, 2])
        self.assertEqual(trace["items"][0]["end"]["path"], [0, "children", 0, "children", 0])
        index = build_test_index(self.snapshot, self.column)
        self.assertEqual(result["graph_id"], build_dataset_test_network(index, [NESTED]).graph_id)

    def test_forks_count_distinct_child_occurrences_and_rows(self):
        a = node("A", children=[node("B"), node("B"), node("C")])
        self.write([[a, a], [node("A", children=[node("B"), node("B")])]])
        result = self.request("forks")
        fork = result["items"][0]
        self.assertEqual([x["id_text"] for x in fork["children"]], ['"B"', '"B"'])
        self.assertEqual((fork["occurrence_count"], fork["record_count"]), (3, 2))
        trace = self.request("fork_occurrences", pattern_id=fork["pattern_id"], limit=1)
        self.assertEqual(trace["total"], 3)
        self.assertNotEqual(trace["items"][0]["children"][0]["occurrence_id"],
                            trace["items"][0]["children"][1]["occurrence_id"])
        members = self.request("fork_members", pattern_id=fork["pattern_id"])
        self.assertEqual([x["id_text"] for x in members["items"]], ['"A"', '"B"', '"B"'])
        all_forks = self.request("forks", min_rows=1)
        self.assertEqual(all_forks["total"], 2)

    def test_paths_and_forks_never_join_across_records_or_parents(self):
        self.write([[node("A", children=[node("B")])],
                    [node("B", children=[node("C")])],
                    [node("A", children=[node("C")]), node("A", children=[node("D")])]])
        summary = self.request("summary")["summary"]
        self.assertEqual((summary["path_patterns"], summary["fork_patterns"]), (0, 0))

    def test_child_roles_and_path_fields_are_preserved(self):
        self.write([[node("A", children=[node("B", other=node("C"))], other=node("D"))],
                    [node("A", children=[node("B", children=[node("C")])], other=node("D"))]])
        rules = [NESTED, OTHER]
        paths = self.request("paths", rules, min_rows=1)
        self.assertEqual(paths["total"], 2)
        self.assertEqual(self.request("paths", rules)["total"], 0)
        forks = self.request("forks", rules)
        self.assertEqual(forks["total"], 1)
        self.assertEqual({x["field"] for x in forks["items"][0]["children"]}, {"children", "other"})
        self.assertEqual(paths["graph_id"], self.request("paths", list(reversed(rules)), min_rows=1)["graph_id"])

    def test_long_path_and_pagination(self):
        chain = node("Z")
        for _ in range(30):
            chain = node("A", children=[chain])
        self.write([[chain], [chain]])
        result = self.request("paths", limit=1)
        self.assertEqual(result["next_offset"], 1)
        longest = self.request("paths", min_rows=1, limit=100)["items"]
        path = next(p for p in longest if p["node_count"] == 31)
        members = self.request("path_members", pattern_id=path["pattern_id"], offset=30)
        self.assertEqual(members["items"][0]["id_text"], '"Z"')

    def test_validation_and_source_revision(self):
        self.write([[node("A", children=[node("B")])]])
        self.assertEqual(self.request("summary", [])["summary"]["recurring_paths"], 0)
        for fields in ({"min_rows": 0}, {"limit": 0}, {"offset": True}):
            with self.assertRaises(MatrixSourceError):
                self.request("paths", **fields)
        with self.assertRaises(MatrixSourceError):
            self.request("path_occurrences", pattern_id="unknown")
        with self.assertRaises(MatrixSourceError):
            self.request("summary", [{"kind": "nested", "field": "absent"}])
        self.path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("summary")


if __name__ == "__main__":
    unittest.main()
