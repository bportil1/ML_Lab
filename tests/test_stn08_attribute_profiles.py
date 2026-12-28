"""STN-08 attribute profiles retain type, context and source boundaries."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_attributes import request_attribute_profiles
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network

NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": None}


class AttributeProfiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tests.csv"
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)

    def write(self, raw_cells):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerows((str(i), cell) for i, cell in enumerate(raw_cells))
        self.snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.column = self.snapshot["columns"][1]["id"]

    def request(self, mode, rules=None, **fields):
        return request_attribute_profiles(self.path, {
            "source": self.snapshot["source"], "column_id": self.column, "rules": [NESTED] if rules is None else rules,
            "mode": mode, "offset": 0, "limit": 20, **fields}, header_mode="present")

    def type_id(self, name):
        return next(t["type_id"] for t in self.request("types", [])["items"] if t["id_text"] == json.dumps(name))

    def test_presence_null_shapes_and_exact_numeric_values(self):
        self.write(['[{"@ID":"A","result":null,"n":9007199254740992,"meta":{"x":1}},'
                    '{"@ID":"A","result":false,"n":9007199254740993,"tags":[]}]',
                    '[{"@ID":"A","n":1.0},{"@ID":"A","result":"false","n":1}]'])
        a = self.type_id("A")
        attrs = self.request("attributes", type_id=a, context_id=None, rules=[])["items"]
        attrs = {x["attribute"]: x for x in attrs}
        self.assertNotIn("@ID", attrs)
        self.assertEqual((attrs["result"]["present_count"], attrs["result"]["missing_count"]), (3, 1))
        self.assertEqual(attrs["result"]["kind_counts"], {"null": 1, "boolean": 1, "string": 1})
        self.assertEqual(attrs["result"]["distinct_scalar_values"], 2)
        self.assertEqual(attrs["meta"]["kind_counts"], {"object": 1})
        self.assertEqual(attrs["tags"]["kind_counts"], {"array": 1})
        self.assertEqual(attrs["n"]["distinct_scalar_values"], 3)
        self.assertEqual((attrs["n"]["numeric_min"], attrs["n"]["numeric_max"]), ("1.0", "9007199254740993"))
        values = self.request("values", type_id=a, context_id=None, attribute="n", rules=[])["items"]
        self.assertEqual(sorted(x["occurrence_count"] for x in values), [1, 1, 2])
        result = self.request("values", type_id=a, context_id=None, attribute="result", rules=[])
        self.assertEqual({x["kind"] for x in result["items"]}, {"null", "boolean", "string"})
        self.assertEqual(self.request("values", type_id=a, context_id=None, attribute="meta", rules=[])["total"], 0)

    def test_contexts_overlap_and_filter_occurrences(self):
        self.write(['[{"@ID":"P","children":[{"@ID":"A","result":1},{"@ID":"A","result":5}]},'
                    '{"@ID":"A","result":2},{"@ID":"A","result":3}]',
                    '[{"@ID":"Q","children":[{"@ID":"A","result":4}]}]'])
        rules = [NESTED, SEQUENCE, {"kind": "sequence", "field": "children"}]
        a = self.type_id("A")
        contexts = self.request("contexts", rules, type_id=a)["items"]
        self.assertGreater(sum(c["occurrence_count"] for c in contexts), 5)
        ctx = next(c for c in contexts if c["kind"] == "nested" and c["source_label"] == '"P"')
        attrs = self.request("attributes", rules, type_id=a, context_id=ctx["context_id"])
        self.assertEqual(attrs["summary"]["selected_occurrences"], 2)
        values = self.request("values", rules, type_id=a, context_id=ctx["context_id"], attribute="result")
        self.assertEqual({v["text"] for v in values["items"]}, {"1", "5"})
        trace = self.request("occurrences", rules, type_id=a, context_id=ctx["context_id"])
        self.assertEqual(trace["items"][0]["path"], [0, "children", 0])
        index = build_test_index(self.snapshot, self.column)
        self.assertEqual(trace["graph_id"], build_dataset_test_network(index, rules).graph_id)

    def test_entry_context_and_paging(self):
        self.write(['[{"@ID":"A","v":1},{"@ID":"A","v":2}]', '[{"@ID":"A","v":3}]'])
        a = self.type_id("A")
        ctx = self.request("contexts", [], type_id=a)["items"][0]
        self.assertEqual((ctx["kind"], ctx["occurrence_count"], ctx["record_count"]), ("entry", 3, 2))
        page = self.request("occurrences", [], type_id=a, context_id=ctx["context_id"], limit=1, offset=1)
        self.assertEqual((page["total"], page["next_offset"], page["items"][0]["path"]), (3, 2, [1]))
        page = self.request("values", [], type_id=a, context_id=None, attribute="v", limit=1)
        self.assertEqual((page["total"], page["next_offset"]), (3, 1))

    def test_invalid_selection_and_stale_source(self):
        self.write(['[{"@ID":"A","v":1}]'])
        a = self.type_id("A")
        for fields in ({"type_id": "unknown", "context_id": None},
                       {"type_id": a, "context_id": "unknown"}):
            with self.assertRaises(MatrixSourceError):
                self.request("attributes", [], **fields)
        with self.assertRaises(MatrixSourceError):
            self.request("values", [], type_id=a, context_id=None, attribute="absent")
        with self.assertRaises(MatrixSourceError):
            self.request("types", [], limit=0)
        with self.assertRaises(MatrixSourceError):
            self.request("types", [{"kind": "nested", "field": "absent"}])
        self.path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
        with self.assertRaises(MatrixSourceChanged):
            self.request("types", [])


if __name__ == "__main__":
    unittest.main()
