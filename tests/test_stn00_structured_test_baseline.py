"""STN-00 baseline probes. These do not implement test-type network extraction."""
import csv
import json
from pathlib import Path
import unittest

from ml_lab.structured import build_hierarchy_index, describe_structure
from ml_lab.structured.adapters.json_data import JSONAdapter

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"


class StructuredTestBaseline(unittest.TestCase):
    def setUp(self):
        self.original = FIXTURE.read_bytes()
        with FIXTURE.open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))

    def tearDown(self):
        self.assertEqual(FIXTURE.read_bytes(), self.original)

    def test_csv_cells_remain_distinct_json_documents(self):
        self.assertEqual([r["record_id"] for r in self.rows], ["r1", "r2", "r3", "r4"])
        cells = [json.loads(r["test_instances"]) for r in self.rows]
        self.assertEqual([cell[0]["@ID"] for cell in cells], ["000", "000", "030", "000"])
        self.assertNotEqual(cells[0][0]["result"], cells[1][0]["result"])
        self.assertEqual([v["@ID"] for v in cells[3][0]["children"][0]["children"]],
                         ["070", "070"])

    def test_json_adapter_indexes_containment_not_test_type_edges(self):
        source = JSONAdapter().from_text(self.rows[0]["test_instances"]).object
        original = source.to_json()
        nodes = {n["id"]: n for n in source.nodes}
        self.assertEqual(nodes["#/0/@ID"]["attributes"]["value"], "000")
        self.assertEqual(nodes["#/0/children/0/@ID"]["attributes"]["value"], "010")
        self.assertEqual(nodes["#/0/children/0/children/0/@ID"]["attributes"]["value"], "070")
        self.assertTrue(all(edge["kind"] == "contains" for edge in source.edges))
        self.assertFalse(source.observations)
        summary = describe_structure(source)
        self.assertEqual(summary["support"]["aligned_observation_rows"], 0)
        self.assertEqual(summary["support"]["nodes"], len(source.nodes))
        self.assertEqual(source.to_json(), original)

    def test_pointer_identity_is_cell_local_and_repeats_are_distinct(self):
        first = JSONAdapter().from_text(self.rows[0]["test_instances"]).object
        second = JSONAdapter().from_text(self.rows[1]["test_instances"]).object
        first_nodes = {n["id"]: n for n in first.nodes}
        second_nodes = {n["id"]: n for n in second.nodes}
        # Identical paths can carry different values in different source cells.
        self.assertEqual(first_nodes["#/0/children/0/@ID"]["attributes"]["value"], "010")
        self.assertEqual(second_nodes["#/0/children/0/@ID"]["attributes"]["value"], "020")
        fourth = JSONAdapter().from_text(self.rows[3]["test_instances"]).object
        index = build_hierarchy_index(fourth)
        p = "#/0/children/0/children"
        self.assertIn(p + "/0", index.children_of(p))
        self.assertIn(p + "/1", index.children_of(p))
        self.assertNotEqual(p + "/0", p + "/1")


if __name__ == "__main__":
    unittest.main()
