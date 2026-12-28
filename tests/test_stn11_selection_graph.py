"""STN-11 source row and occurrence selections stay revision bound."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network
from ml_lab.data.structured_test_selection import build_selection_graph, request_test_selection_graph

NESTED = {"kind": "nested", "field": "children"}


class SelectionGraph(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tests.csv"
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "tests"])
            for i, cell in enumerate(([{"@ID": "A", "children": [{"@ID": "B"}, {"@ID": "B"}]}],
                                      [{"@ID": "A", "children": [{"@ID": "B"}]}], [])):
                writer.writerow([i, json.dumps(cell)])
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]
        self.index = build_test_index(self.snapshot, self.column)
        self.rows = [row for row, _ in self.index.list_rows]

    def test_row_selection_and_exact_repeated_occurrence(self):
        graph = build_selection_graph(self.index, [NESTED], row_id=self.rows[0])
        network = build_dataset_test_network(self.index, [NESTED])
        self.assertEqual(graph["graph_id"], network.graph_id)
        self.assertEqual((graph["row_nodes"], graph["row_edges"]), (3, 2))
        b = next(n for n in graph["inspector"]["nodes"].values() if n["path"] == [0, "children", 1])
        selected = build_selection_graph(self.index, [NESTED], row_id=self.rows[0], occurrence_id=b["occurrence_id"])
        marked = [n for n in selected["inspector"]["nodes"].values() if n["matched"]]
        self.assertEqual([n["path"] for n in marked], [[0, "children", 1]])
        with self.assertRaises(MatrixSourceError):
            build_selection_graph(self.index, [NESTED], row_id=self.rows[1], occurrence_id=b["occurrence_id"])

    def test_empty_cell_and_invalid_selection(self):
        empty = build_selection_graph(self.index, [NESTED], row_id=self.rows[2])
        self.assertEqual((empty["row_number"], empty["row_nodes"], empty["page_count"]), (3, 0, 1))
        for row, page in [("unknown", 0), (self.rows[0], True), (self.rows[0], 1)]:
            with self.assertRaises(MatrixSourceError):
                build_selection_graph(self.index, [NESTED], row_id=row, page=page)

    def test_source_revision_and_request_validation(self):
        payload = {"source": self.snapshot["source"], "column_id": self.column, "rules": [NESTED],
                   "row_id": self.rows[0], "occurrence_id": None, "page": 0}
        self.assertEqual(request_test_selection_graph(self.path, payload, header_mode="present")["row_nodes"], 3)
        with self.assertRaises(MatrixSourceError):
            request_test_selection_graph(self.path, {**payload, "extra": 1}, header_mode="present")
        self.path.write_text("record_id,tests\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            request_test_selection_graph(self.path, payload, header_mode="present")


if __name__ == "__main__":
    unittest.main()
