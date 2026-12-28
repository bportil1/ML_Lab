"""STN-02 identity and source-tracing regression tests."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index, request_test_identity

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"


class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tests.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]

    def request(self, mode, **fields):
        return request_test_identity(self.path, {"source": self.snapshot["source"],
            "column_id": self.column, "mode": mode, **fields}, header_mode="present")

    def test_nested_types_occurrences_and_record_support(self):
        report = self.request("types", offset=0, limit=100)
        types = {item["id_text"]: item for item in report["items"]}
        self.assertEqual(report["summary"]["occurrences"], 12)
        self.assertEqual(report["summary"]["types"], 6)
        self.assertEqual(types['"070"']["occurrence_count"], 4)
        self.assertEqual(types['"070"']["record_count"], 3)
        self.assertEqual(types['"000"']["record_count"], 3)
        self.assertEqual(report["summary"]["diagnostics"], {})
        first = self.request("occurrences", type_id=types['"070"']["type_id"], offset=0, limit=2)
        second = self.request("occurrences", type_id=types['"070"']["type_id"], offset=2, limit=2)
        all_items = first["items"] + second["items"]
        self.assertEqual(len({item["occurrence_id"] for item in all_items}), 4)
        self.assertEqual([item["row_number"] for item in all_items], [1, 2, 4, 4])
        self.assertNotEqual(all_items[-1]["path"], all_items[-2]["path"])
        selected = all_items[-1]
        detail = self.request("inspect", row_id=selected["row_id"], path=list(selected["path"]),
                              occurrence_id=selected["occurrence_id"])
        self.assertEqual(json.loads(detail["instance_json"]), {"@ID": "070"})
        self.assertIsNone(second["next_offset"])

    def test_typed_ids_diagnostics_and_exact_numeric_attributes(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["a", '[{"@ID":"1"},{"@ID":1,"v":1.2300e+4},{"@ID":1.0},'
                                  '{"@ID":null},{"@ID":false},{},{"@ID":""},3]'])
            writer.writerow(["b", '[{"@ID":1e0}]'])
            writer.writerow(["c", 'not JSON'])
            writer.writerow(["d", '{"@ID":"ignored"}'])
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]
        report = self.request("types", offset=0, limit=20)
        self.assertEqual(report["summary"]["types"], 2)
        self.assertEqual(report["summary"]["unidentified_occurrences"], 4)
        self.assertEqual(report["summary"]["diagnostics"]["non_object_entry"], 1)
        self.assertEqual(report["summary"]["diagnostics"]["invalid_json"], 1)
        numeric = next(t for t in report["items"] if t["id_kind"] == "number")
        self.assertEqual((numeric["occurrence_count"], numeric["record_count"]), (3, 2))
        entry = self.request("occurrences", type_id=numeric["type_id"], offset=0, limit=10)["items"][0]
        detail = self.request("inspect", row_id=entry["row_id"], path=list(entry["path"]),
                              occurrence_id=entry["occurrence_id"])
        self.assertIn("1.2300e+4", detail["instance_json"])
        unknown = self.request("occurrences", type_id=None, offset=0, limit=10)
        self.assertEqual(unknown["total"], 4)

    def test_stale_source_and_forged_references_rejected(self):
        report = self.request("types", offset=0, limit=10)
        entry = self.request("occurrences", type_id=report["items"][0]["type_id"],
                             offset=0, limit=10)["items"][0]
        fields = {"row_id": entry["row_id"], "path": list(entry["path"]),
                  "occurrence_id": entry["occurrence_id"]}
        with self.assertRaises(MatrixSourceError):
            self.request("inspect", **{**fields, "occurrence_id": "forged"})
        with self.assertRaises(MatrixSourceError):
            self.request("inspect", **{**fields, "path": [True]})
        with self.assertRaises(MatrixSourceError):
            self.request("occurrences", type_id="unknown", offset=0, limit=10)
        self.path.write_text("record_id,test_instances\nnew,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("inspect", **fields)
        with self.assertRaises(MatrixSourceChanged):
            self.request("types", offset=0, limit=10)

    def test_large_decimal_ids_remain_distinct(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["a", '[{"@ID":9007199254740992.0},{"@ID":9007199254740993.0}]'])
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]
        self.assertEqual(self.request("types", offset=0, limit=10)["summary"]["types"], 2)


if __name__ == "__main__":
    unittest.main()
