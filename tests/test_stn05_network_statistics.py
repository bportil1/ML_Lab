"""STN-05 prevalence denominators and occurrence-level record structure."""
import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_statistics import (
    _histogram_summary, _record_metrics, build_test_statistics, request_test_statistics,
)

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"
NESTED = {"kind": "nested", "field": "children"}


class NetworkStatistics(unittest.TestCase):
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
        return request_test_statistics(self.path, {
            "source": self.snapshot["source"], "column_id": self.column, "rules": [NESTED],
            "mode": mode, "offset": 0, "limit": 20, **fields}, header_mode="present")

    def test_frequencies_and_record_structure(self):
        summary = self.request("summary")["summary"]
        self.assertEqual((summary["source_rows"], summary["valid_list_rows"]), (4, 4))
        self.assertEqual(summary["identified_occurrences"], 12)
        self.assertEqual(summary["edge_occurrences"], 8)
        self.assertEqual(summary["metrics"]["nodes"]["mean"], 3)
        self.assertEqual(summary["metrics"]["depth"]["mean"], 1.75)
        self.assertEqual(summary["metrics"]["branching_nodes"]["max"], 1)
        node = next(n for n in self.request("types")["items"] if n["id_text"] == '"070"')
        self.assertEqual((node["occurrence_count"], node["record_count"]), (4, 3))
        self.assertEqual(node["record_prevalence"], .75)
        self.assertAlmostEqual(node["occurrence_share"], 4 / 12)
        edge = next(e for e in self.request("edges")["items"]
                    if e["source_label"] == '"010"' and e["target_label"] == '"070"')
        self.assertEqual((edge["occurrence_count"], edge["record_count"]), (3, 2))
        self.assertEqual(edge["record_prevalence"], .5)
        self.assertEqual(edge["occurrence_share"], 3 / 8)
        depth = self.request("distribution", metric="depth", limit=1)
        self.assertEqual(depth["items"], [{"value": 1, "rows": 1}])
        self.assertEqual(depth["next_offset"], 1)

    def test_invalid_empty_and_unidentified_rows_have_explicit_denominators(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            for key, cell in [("a", '[{"@ID":"A"}]'), ("b", '[]'), ("c", 'bad'),
                              ("d", '[{}]'), ("e", '{}')]:
                writer.writerow([key, cell])
        self.reload()
        summary = self.request("summary", rules=[])["summary"]
        self.assertEqual((summary["valid_list_rows"], summary["excluded_cell_rows"]), (3, 2))
        node = self.request("types", rules=[])["items"][0]
        self.assertEqual(node["record_prevalence"], .2)
        self.assertEqual(node["valid_list_prevalence"], 1 / 3)
        self.assertEqual(summary["metrics"]["depth"]["count"], 1)
        self.assertEqual(summary["metrics"]["nodes"]["count"], 3)
        records = self.request("records", rules=[])["items"]
        self.assertEqual([r["row_number"] for r in records], [1, 2, 4])
        self.assertEqual(records[1]["depth_status"], "empty")
        self.assertEqual(records[2]["unidentified"], 1)

    def test_depth_uses_occurrences_not_merged_types(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["a", '[{"@ID":"A","children":[{"@ID":"B"}]}]'])
            writer.writerow(["b", '[{"@ID":"B","children":[{"@ID":"A"}]}]'])
        self.reload()
        summary = self.request("summary")["summary"]
        self.assertEqual(summary["cyclic_rows"], 0)
        self.assertEqual(summary["metrics"]["depth"]["max"], 1)

    def test_dag_cycles_and_parallel_relationships(self):
        nodes = [SimpleNamespace(occurrence_id=n) for n in "abcd"]
        def edge(a, b):
            return {"source": {"occurrence_id": a}, "target": {"occurrence_id": b}}
        dag = _record_metrics(nodes, [edge("a", "b"), edge("a", "c"), edge("b", "d"),
                                      edge("c", "d"), edge("a", "b")])
        self.assertEqual((dag["depth"], dag["branching_nodes"], dag["edges"]), (2, 1, 5))
        cycle = _record_metrics(nodes, [edge("a", "b"), edge("b", "a")])
        self.assertIsNone(cycle["depth"])
        self.assertEqual(cycle["depth_status"], "cyclic")
        self.assertEqual(cycle["components"], 3)
        self.assertEqual(_histogram_summary({0: 1, 2: 2, 4: 1})["median"], 2)

    def test_validation_and_changed_source(self):
        with self.assertRaises(MatrixSourceError):
            self.request("distribution", metric="unknown")
        with self.assertRaises(MatrixSourceError):
            self.request("summary", offset=1)
        with self.assertRaises(MatrixSourceError):
            self.request("types", limit=True)
        self.path.write_text("record_id,test_instances\nnew,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("summary")


if __name__ == "__main__":
    unittest.main()
