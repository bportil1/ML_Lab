"""STN-04 type unions, components and exact occurrence trace."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network, request_dataset_test_network

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"
NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": "children"}


class DatasetNetwork(unittest.TestCase):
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

    def request(self, mode, rules=None, **fields):
        return request_dataset_test_network(self.path, {
            "source": self.snapshot["source"], "column_id": self.column,
            "rules": [NESTED] if rules is None else rules, "mode": mode,
            "offset": 0, "limit": 20, **fields}, header_mode="present")

    def test_union_components_and_edge_trace(self):
        result = self.request("components")
        self.assertEqual(result["summary"]["types"], 6)
        self.assertEqual(result["summary"]["directed_edges"], 5)
        self.assertEqual(result["summary"]["edge_occurrences"], 8)
        self.assertEqual(result["summary"]["weak_components"], 2)
        self.assertEqual(sorted(c["type_count"] for c in result["items"]), [2, 4])
        edges = self.request("edges", component_id=None)["items"]
        edge = next(e for e in edges if e["source_label"] == '"010"' and e["target_label"] == '"070"')
        self.assertEqual((edge["occurrence_count"], edge["record_count"]), (3, 2))
        first = self.request("edge_occurrences", edge_id=edge["edge_id"], limit=2)
        last = self.request("edge_occurrences", edge_id=edge["edge_id"], offset=first["next_offset"], limit=2)
        self.assertEqual([e["source"]["row_number"] for e in first["items"] + last["items"]], [1, 4, 4])
        self.assertEqual(len({e["edge_id"] for e in first["items"] + last["items"]}), 3)
        self.assertIsNone(last["next_offset"])
        component = edge["component_id"]
        self.assertEqual(self.request("nodes", component_id=component)["total"], 4)
        self.assertEqual(self.request("edges", component_id=component)["total"], 4)

    def test_no_invented_edges_and_isolated_types(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["r1", '[{"@ID":"A","children":[{"@ID":"B","children":[{"@ID":"C"}]}]}]'])
            writer.writerow(["r2", '[{"@ID":"D","children":[{"@ID":"B","children":[{"@ID":"E"}]}]}]'])
            writer.writerow(["r3", '[{"@ID":"Z"}]'])
        self.reload()
        edges = self.request("edges", component_id=None)["items"]
        pairs = {(e["source_label"], e["target_label"]) for e in edges}
        self.assertEqual(pairs, {('"A"', '"B"'), ('"B"', '"C"'), ('"D"', '"B"'), ('"B"', '"E"')})
        result = self.request("components")
        self.assertEqual(result["summary"]["weak_components"], 2)
        self.assertEqual(result["summary"]["isolated_types"], 1)
        no_links = self.request("components", rules=[])
        self.assertEqual(no_links["summary"]["weak_components"], 6)
        self.assertEqual(no_links["summary"]["directed_edges"], 0)

    def test_self_loops_rule_identity_and_stable_graph_id(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["r1", '[{"@ID":"A","children":[{"@ID":"A"},{"@ID":"A"}]}]'])
        self.reload()
        a = self.request("edges", rules=[NESTED, SEQUENCE], component_id=None)
        b = self.request("edges", rules=[SEQUENCE, NESTED], component_id=None)
        self.assertEqual(a["graph_id"], b["graph_id"])
        self.assertEqual(a["summary"]["directed_edges"], 2)
        self.assertTrue(all(e["source_type_id"] == e["target_type_id"] for e in a["items"]))
        self.assertEqual(a["summary"]["isolated_types"], 0)
        index = build_test_index(self.snapshot, self.column)
        self.assertEqual(build_dataset_test_network(index, [NESTED]).edge_occurrence_count, 2)

    def test_validation_and_source_revision(self):
        with self.assertRaises(MatrixSourceError):
            self.request("nodes", component_id="unknown")
        with self.assertRaises(MatrixSourceError):
            self.request("edge_occurrences", edge_id="unknown")
        with self.assertRaises(MatrixSourceError):
            self.request("components", rules=[NESTED, NESTED])
        with self.assertRaises(MatrixSourceError):
            self.request("components", rules=[{"kind": "nested", "field": "missing"}])
        with self.assertRaises(MatrixSourceError):
            self.request("components", offset=True)
        self.path.write_text("record_id,test_instances\nnew,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("components")


if __name__ == "__main__":
    unittest.main()
