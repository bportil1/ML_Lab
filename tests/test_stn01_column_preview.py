"""STN-01 source-bound column preview, using the actual CSV owner reader."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_preview import (
    ID_DISPLAY_CHARS, ID_PREVIEW_SIZE, _cell_preview, preview_structured_test_column,
)

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"


class TestColumnPreview(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tests.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        # The owner still reads, hashes, parses and rechecks the real file.
        # Substitute only the Shared snapshot validator for this isolated test.
        self.contract = patch("ml_lab.data.matrix_owner._contract",
                              return_value=(lambda snapshot: snapshot, None))
        self.contract.start()
        self.addCleanup(self.contract.stop)
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]

    def request(self, **changes):
        return {"source": self.snapshot["source"], "column_id": self.column,
                "offset": 0, "limit": 2, **changes}

    def preview(self, **changes):
        return preview_structured_test_column(self.path, self.request(**changes), header_mode="present")

    def test_paging_preserves_source_and_repeated_ids(self):
        original = self.path.read_bytes()
        first = self.preview()
        self.assertEqual(first["total_rows"], 4)
        self.assertEqual(first["next_offset"], 2)
        self.assertEqual(first["rows"][0]["ids"][0]["text"], '"000"')
        self.assertEqual(first["rows"][0]["row_id"], self.snapshot["rows"][0]["id"])
        last = self.preview(offset=first["next_offset"])
        self.assertIsNone(last["next_offset"])
        self.assertEqual(last["previous_offset"], 0)
        self.assertEqual(last["rows"][1]["entry_count"], 1)
        self.assertEqual(self.path.read_bytes(), original)

    def test_malformed_and_non_list_values_are_distinct(self):
        cases = [(None, "source_null"), ("", "empty_cell"), ("{}", "not_list"),
                 ("[]", "empty_list"), ('[{"@ID":"001"},null,3]', "mixed_list"),
                 ('[{"@ID":"a","@ID":"b"}]', "invalid_json"), ("[NaN]", "invalid_json")]
        for raw, status in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_cell_preview(raw)["status"], status)
        result = _cell_preview('[{"@ID":"001"},{"@ID":null},{"@ID":false},{},{"@ID":7}]')
        self.assertEqual(result["status"], "list_of_objects")
        self.assertEqual(result["identified_count"], 2)
        self.assertEqual([item["position"] for item in result["ids"]], [0, 4])

    def test_preview_limits_are_visible_and_do_not_change_counts(self):
        raw = json.dumps([{"@ID": "x" * 200}] * (ID_PREVIEW_SIZE + 2))
        result = _cell_preview(raw)
        self.assertEqual(result["identified_count"], ID_PREVIEW_SIZE + 2)
        self.assertTrue(result["ids_truncated"])
        self.assertTrue(result["ids"][0]["truncated"])
        self.assertEqual(len(result["ids"][0]["text"]), ID_DISPLAY_CHARS)

    def test_stale_source_and_invalid_requests_fail_closed(self):
        self.path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.preview()
        for changes in ({"offset": -1}, {"limit": 0}, {"limit": 101}, {"offset": True},
                        {"column_id": ""}, {"source": None}):
            with self.subTest(changes=changes), self.assertRaises(MatrixSourceError):
                self.preview(**changes)
        with self.assertRaises(MatrixSourceError):
            preview_structured_test_column(self.path, {**self.request(), "path": "/tmp/other"})

    def test_unknown_column_and_out_of_range_page(self):
        with self.assertRaises(MatrixSourceError):
            self.preview(column_id="not-a-column")
        with self.assertRaises(MatrixSourceError):
            self.preview(offset=5)


if __name__ == "__main__":
    unittest.main()
