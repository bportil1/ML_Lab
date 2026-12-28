"""STN-03 explicit relationship rules and occurrence-level provenance."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_relationships import (
    iter_test_relationships, request_test_relationships,
)

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"
NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": "children"}
ROOT_SEQUENCE = {"kind": "sequence", "field": None}


class TestRelationships(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tests.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)
        self.reload()

    def reload(self):
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]

    def request(self, mode, **fields):
        return request_test_relationships(self.path, {"source": self.snapshot["source"],
            "column_id": self.column, "mode": mode, **fields}, header_mode="present")

    def test_nested_edges_preserve_occurrences_and_rows(self):
        options = self.request("options")["options"]
        self.assertIn({"rule": NESTED, "candidate_edges": 8}, options)
        report = self.request("preview", rules=[NESTED], offset=0, limit=3)
        self.assertEqual((report["total_edges"], report["record_count"]), (8, 4))
        self.assertEqual(report["next_offset"], 3)
        first = report["edges"][0]
        self.assertEqual(first["source"]["path"], [0])
        self.assertEqual(first["target"]["path"], [0, "children", 0])
        self.assertEqual(first["source"]["row_id"], first["target"]["row_id"])
        self.assertEqual(first["source_path"], [0, "children", 0])
        index = build_test_index(self.snapshot, self.column)
        edges = list(iter_test_relationships(index, [NESTED]))
        self.assertEqual(len({edge["edge_id"] for edge in edges}), 8)
        self.assertEqual(edges[:3], report["edges"])

    def test_explicit_multiple_rules_and_no_bridging(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["r1", '[{"@ID":"A"},{"@ID":"B"},null,{"@ID":"C"},{"@ID":"D"}]'])
            writer.writerow(["r2", '[{"@ID":"A","children":[{"@ID":"A"},{"@ID":"A"}]}]'])
            writer.writerow(["r3", '[{"@ID":"E"}]'])
        self.reload()
        report = self.request("preview", rules=[ROOT_SEQUENCE, NESTED, SEQUENCE], offset=0, limit=100)
        self.assertEqual(report["total_edges"], 5)  # two root, two nested, one sibling
        self.assertEqual(report["record_count"], 2)
        for edge in report["edges"]:
            self.assertEqual(edge["source"]["row_id"], edge["target"]["row_id"])
            self.assertNotEqual(edge["source"]["occurrence_id"], edge["target"]["occurrence_id"])
        root = [e for e in report["edges"] if e["field"] is None]
        self.assertEqual([(e["source"]["path"], e["target"]["path"]) for e in root],
                         [([0], [1]), ([3], [4])])
        repeated = [e for e in report["edges"] if e["kind"] == "nested"]
        self.assertEqual(repeated[0]["source"]["type_id"], repeated[0]["target"]["type_id"])
        self.assertNotEqual(repeated[0]["target"]["occurrence_id"], repeated[1]["target"]["occurrence_id"])

    def test_unidentified_nodes_do_not_create_edges(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["r1", '[{"@ID":"A"},{"@ID":null},{"@ID":"B"}]'])
        self.reload()
        result = self.request("options")
        self.assertEqual(result["options"], [])
        self.assertEqual(result["unidentified_occurrences"], 1)
        with self.assertRaises(MatrixSourceError):
            self.request("preview", rules=[ROOT_SEQUENCE], offset=0, limit=10)

    def test_validation_and_stale_source(self):
        for rules in ([], [NESTED, NESTED], [{"kind": "nested", "field": None}],
                      [{"kind": "unknown", "field": "children"}],
                      [{"kind": "nested", "field": "absent"}]):
            with self.subTest(rules=rules), self.assertRaises(MatrixSourceError):
                self.request("preview", rules=rules, offset=0, limit=10)
        with self.assertRaises(MatrixSourceError):
            self.request("preview", rules=[NESTED], offset=True, limit=10)
        with self.assertRaises(MatrixSourceError):
            self.request("preview", rules=[NESTED], offset=100, limit=10)
        self.path.write_text("record_id,test_instances\nnew,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("options")


if __name__ == "__main__":
    unittest.main()
