"""STN-14 end-to-end owner workflow against independently specified fixtures."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data import matrix_owner
from ml_lab.data.structured_test_preview import preview_structured_test_column
from ml_lab.data.structured_test_identity import request_test_identity
from ml_lab.data.structured_test_relationships import request_test_relationships
from ml_lab.data.structured_test_network import request_dataset_test_network
from ml_lab.data.structured_test_statistics import request_test_statistics
from ml_lab.data.structured_test_patterns import request_test_patterns
from ml_lab.data.structured_test_motifs import request_test_motifs
from ml_lab.data.structured_test_attributes import request_attribute_profiles
from ml_lab.data.structured_test_graph_view import request_test_graph_view
from ml_lab.data.structured_test_match_graph import request_test_match_graph
from ml_lab.data.structured_test_selection import request_test_selection_graph
from ml_lab.artifacts.structured_test_checkpoints import (
    publish_test_checkpoint, restore_test_checkpoint, list_test_checkpoints,
)

FIXTURE = Path(__file__).parent / "fixtures/stn14/acceptance.csv"
NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": None}


class WorkflowAcceptance(unittest.TestCase):
    real_shared = False

    def setUp(self):
        if self.real_shared:
            try:
                matrix_owner._contract()
            except matrix_owner.MatrixSourceError as exc:
                self.skipTest(str(exc))
        else:
            contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
            contract.start()
            self.addCleanup(contract.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "acceptance.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        self.original = self.path.read_bytes()
        self.snapshot = matrix_owner.resolve_matrix_source(self.path, header_mode="present")
        self.source = self.snapshot["source"]
        self.column = self.snapshot["columns"][1]["id"]

    def call(self, function, **fields):
        return function(self.path, {"source": self.source, "column_id": self.column, **fields},
                        header_mode="present")

    def page(self, function, mode, rules=None, **fields):
        return self.call(function, mode=mode, rules=[NESTED] if rules is None else rules,
                         offset=0, limit=100, **fields)

    def test_network_to_exact_source_and_checkpoint_branches(self):
        preview = self.call(preview_structured_test_column, offset=0, limit=20)
        self.assertEqual(preview["total_rows"], 9)
        types = self.call(request_test_identity, mode="types", offset=0, limit=100)
        by_label = {(t["id_kind"], t["id_text"]): t for t in types["items"]}
        self.assertEqual(len(by_label), 9)
        self.assertNotEqual(by_label[("number", "1")]["type_id"], by_label[("string", '"1"')]["type_id"])
        a = by_label[("string", '"A"')]
        b = by_label[("string", '"B"')]
        self.assertEqual((a["occurrence_count"], a["record_count"]), (4, 4))
        options = self.call(request_test_relationships, mode="options")["options"]
        self.assertTrue(any(x["rule"] == NESTED for x in options))
        network = self.page(request_dataset_test_network, "components")
        summary = network["summary"]
        self.assertEqual((summary["types"], summary["directed_edges"], summary["edge_occurrences"],
                          summary["weak_components"], summary["isolated_types"],
                          summary["unidentified_occurrences"]), (9, 6, 10, 4, 3, 1))
        stats = self.page(request_test_statistics, "summary")
        self.assertEqual(stats["graph_id"], network["graph_id"])
        self.assertEqual((stats["summary"]["source_rows"], stats["summary"]["valid_list_rows"],
                          stats["summary"]["identified_occurrences"]), (9, 8, 18))
        self.assertEqual(stats["summary"]["metrics"]["depth"]["max"], 2)
        edges = self.page(request_dataset_test_network, "edges", component_id=None)["items"]
        pairs = {(e["source_label"], e["target_label"]): e for e in edges}
        self.assertEqual(set(pairs), {('"A"','"B"'), ('"B"','"C"'), ('"A"','"D"'),
                                      ('"X"','"B"'), ('"B"','"E"'), ('"C"','"A"')})
        ab = pairs[('"A"', '"B"')]
        self.assertEqual((ab["occurrence_count"], ab["record_count"]), (3, 3))
        traces = self.page(request_dataset_test_network, "edge_occurrences", edge_id=ab["edge_id"])["items"]
        self.assertEqual([x["source"]["row_number"] for x in traces], [1, 2, 6])
        endpoint = traces[0]["target"]
        detail = self.call(request_test_identity, mode="inspect", row_id=endpoint["row_id"],
                           path=endpoint["path"], occurrence_id=endpoint["occurrence_id"])
        self.assertEqual(json.loads(detail["instance_json"])["@ID"], "B")
        graph = self.call(request_test_graph_view, rules=[NESTED], page=0)
        self.assertEqual(graph["graph_id"], network["graph_id"])
        self.assertEqual(len(graph["view"]["edges"]), 6)
        self.assertEqual(graph["maxima"]["edges"]["occurrence_count"], 3)

        subtrees = self.page(request_test_patterns, "subtrees")["items"]
        subtree = next(x for x in subtrees if x["root_label"] == '"A"' and x["node_count"] == 3)
        self.assertEqual((subtree["occurrence_count"], subtree["record_count"]), (2, 2))
        motifs = self.page(request_test_motifs, "paths", min_rows=1)["items"]
        abc = next(x for x in motifs if x["start"]["id_text"] == '"A"' and x["end"]["id_text"] == '"C"')
        self.assertEqual((abc["occurrence_count"], abc["record_count"]), (3, 3))
        self.assertFalse(any(x["start"]["id_text"] == '"A"' and x["end"]["id_text"] == '"E"'
                             for x in motifs))  # A→B and B→E occur in different rows.
        matched = self.call(request_test_match_graph, rules=[NESTED], kind="subtree",
                            pattern_id=subtree["pattern_id"], match_offset=1, page=0)
        self.assertEqual((matched["row_number"], matched["matched_nodes"], matched["matched_edges"]), (6, 3, 2))
        marked = [v for v in matched["inspector"]["nodes"].values() if v["matched"]]
        self.assertEqual({v["row_id"] for v in marked}, {self.snapshot["rows"][5]["id"]})
        selected = self.call(request_test_selection_graph, rules=[NESTED], row_id=endpoint["row_id"],
                             occurrence_id=endpoint["occurrence_id"], page=0)
        self.assertEqual(selected["matched_nodes"], 1)
        self.assertTrue(selected["inspector"]["nodes"][endpoint["occurrence_id"]]["matched"])

        forks = self.page(request_test_motifs, "forks", min_rows=1)["items"]
        fork = next(x for x in forks if x["root"]["id_text"] == '"A"' and
                    {c["id_text"] for c in x["children"]} == {'"B"', '"D"'})
        fork_match = self.call(request_test_match_graph, rules=[NESTED], kind="fork",
                               pattern_id=fork["pattern_id"], match_offset=0, page=0)
        self.assertEqual((fork_match["row_number"], fork_match["matched_nodes"], fork_match["matched_edges"]),
                         (2, 3, 2))
        contexts = self.page(request_attribute_profiles, "contexts", type_id=b["type_id"])["items"]
        self.assertEqual({x["source_label"]: x["record_count"] for x in contexts}, {'"A"': 3, '"X"': 1})
        attrs = self.page(request_attribute_profiles, "attributes", type_id=a["type_id"], context_id=None)
        voltage = next(x for x in attrs["items"] if x["attribute"] == "voltage")
        self.assertEqual((voltage["present_count"], voltage["numeric_min"], voltage["numeric_max"]), (4, "10", "30"))
        root = publish_test_checkpoint(self.root, self.path, source=self.source, column_id=self.column,
                                       rules=[NESTED], header_mode="present", label="Nested")
        branch = publish_test_checkpoint(self.root, self.path, source=self.source, column_id=self.column,
            rules=[], header_mode="present", label="Unlinked", parent_id=root["id"])
        restored = restore_test_checkpoint(self.root, branch["id"], expected_source=self.source)
        self.assertEqual((restored["parent"]["id"], restored["rules"]), (root["id"], []))
        self.assertEqual(len(list_test_checkpoints(self.root, self.source, self.column)), 2)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_tsv_preserves_counts_and_source_binding(self):
        tsv = self.root / "acceptance.tsv"
        with self.path.open(newline="", encoding="utf-8") as source, tsv.open("w", newline="", encoding="utf-8") as out:
            csv.writer(out, delimiter="\t").writerows(csv.reader(source))
        snapshot = matrix_owner.resolve_matrix_source(tsv, header_mode="present")
        self.assertNotEqual(snapshot["source"]["artifact_id"], self.source["artifact_id"])
        result = request_dataset_test_network(tsv, {"source": snapshot["source"],
            "column_id": snapshot["columns"][1]["id"], "rules": [NESTED],
            "mode": "components", "offset": 0, "limit": 20}, header_mode="present")
        self.assertEqual((result["summary"]["types"], result["summary"]["edge_occurrences"]), (9, 10))
        with self.assertRaises(matrix_owner.MatrixSourceChanged):
            request_dataset_test_network(tsv, {"source": self.source, "column_id": self.column,
                "rules": [NESTED], "mode": "components", "offset": 0, "limit": 20}, header_mode="present")

    def test_flat_sequence_gaps_and_revision_rejection(self):
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "test_instances"])
            writer.writerow(["one", json.dumps([{"@ID": "A"}, {"@ID": "B"}, {"@ID": "C"}, {},
                                                {"@ID": "D"}, {"@ID": "E"}])])
            writer.writerow(["two", json.dumps([{"@ID": "A"}, {"@ID": "B"}, {"@ID": "C"}])])
        with self.assertRaises(matrix_owner.MatrixSourceChanged):
            self.page(request_dataset_test_network, "components")
        snapshot = matrix_owner.resolve_matrix_source(self.path, header_mode="present")
        self.source = snapshot["source"]
        self.column = snapshot["columns"][1]["id"]
        sequences = self.page(request_test_patterns, "sequences", rules=[SEQUENCE])["items"]
        abc = next(x for x in sequences if [n["id_text"] for n in x["preview"]] == ['"A"', '"B"', '"C"'])
        self.assertEqual((abc["occurrence_count"], abc["record_count"]), (2, 2))
        match = self.call(request_test_match_graph, rules=[SEQUENCE], kind="sequence",
                          pattern_id=abc["pattern_id"], match_offset=0, page=0)
        self.assertEqual((match["matched_nodes"], match["matched_edges"]), (3, 2))


class WorkflowWithInstalledShared(WorkflowAcceptance):
    real_shared = True

    def test_http_graph_and_checkpoint_round_trip(self):
        try:
            from flask import Flask, url_for
        except ImportError:
            self.skipTest("Flask UI extra is not installed")
        from ml_lab.ui import create_ui_blueprint
        app = Flask(__name__)
        app.config["TESTING"] = True
        blueprint = create_ui_blueprint(name="stn14", experiment_project_root=self.root)
        app.register_blueprint(blueprint, url_prefix="/ml")
        token = blueprint.ml_lab_path_signer(str(self.path))
        with app.test_request_context():
            graph_url = url_for("stn14.owned_matrix_test_graph", token=token, header_mode="present")
            checkpoint_url = url_for("stn14.owned_matrix_test_checkpoint", token=token, header_mode="present")
            matrix_url = url_for("stn14.matrix_editor", token=token, header_mode="present")
            open_url = url_for("stn14.resume_test_checkpoint")
        client = app.test_client()
        self.assertEqual(client.get(matrix_url).status_code, 200)
        graph = client.post(graph_url, json={"source": self.source, "column_id": self.column,
                                            "rules": [NESTED], "page": 0})
        self.assertEqual(graph.status_code, 200, graph.get_data(as_text=True))
        self.assertEqual(graph.get_json()["summary"]["directed_edges"], 6)
        saved = client.post(checkpoint_url, json={"mode": "save", "source": self.source,
            "column_id": self.column, "rules": [NESTED], "parent_id": None, "label": "Acceptance"})
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        checkpoint = saved.get_json()["checkpoint"]
        opened = client.get(open_url, query_string={"checkpoint_id": checkpoint["id"]}, follow_redirects=True)
        self.assertEqual(opened.status_code, 200, opened.get_data(as_text=True))
        self.assertIn(b"data-test-restore-id", opened.data)
        restored = client.post(checkpoint_url, json={"mode": "restore", "source": self.source,
                                                    "checkpoint_id": checkpoint["id"]})
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.get_json()["checkpoint"]["graph_id"], graph.get_json()["graph_id"])
        self.assertEqual(self.path.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
