"""STN-09 graph projection and complete page coverage."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source
from ml_lab.data.structured_test_identity import build_test_index
from ml_lab.data.structured_test_network import build_dataset_test_network
from ml_lab.data.structured_test_graph_view import make_test_graph_view, request_test_graph_view

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"
RULES = [{"kind": "nested", "field": "children"}]


def synthetic_network(n, pairs):
    nodes = {str(i): {"type_id": str(i), "id_text": str(i), "id_text_truncated": False,
                      "occurrence_count": i + 1, "record_count": 1, "isolated": True}
             for i in range(n)}
    edges = {}
    for i, (a, b) in enumerate(pairs):
        a, b = str(a), str(b)
        nodes[a]["isolated"] = nodes[b]["isolated"] = False
        key = f"edge:{i:06}"
        edges[key] = {"edge_id": key, "source_type_id": a, "target_type_id": b,
                      "kind": "nested", "field": "children", "occurrence_count": i + 1, "record_count": 1}
    return SimpleNamespace(nodes=nodes, edges=edges, graph_id="test-network:synthetic",
                           source={}, column={}, rules=[], summary=lambda: {})


class NetworkGraph(unittest.TestCase):
    def test_exhaustive_projection_and_frequencies(self):
        network = synthetic_network(4, [(0, 1), (1, 0), (1, 1)])
        result = make_test_graph_view(network)
        view = result["view"]
        self.assertTrue(result["exhaustive"])
        self.assertEqual(view["display"]["coverage"], {"scope": "exhaustive", "total_nodes": 4, "total_edges": 3})
        self.assertEqual(len(view["nodes"]), 4)
        self.assertEqual(len(view["edges"]), 3)
        self.assertEqual(result["maxima"]["edges"]["occurrence_count"], 3)
        self.assertEqual(view["overlays"]["nodes"]["3"]["metrics"][0]["value"], 4)
        self.assertEqual(view["overlays"]["edges"]["edge:000002"]["metrics"][1]["value"], 1)
        positions = [(n["position"]["x"], n["position"]["y"]) for n in view["nodes"]]
        self.assertEqual(len(set(positions)), 4)
        self.assertEqual(result, make_test_graph_view(network))

    def test_paging_covers_edges_and_isolated_nodes(self):
        network = synthetic_network(900, [(i, i + 1) for i in range(420)])
        first = make_test_graph_view(network)
        self.assertFalse(first["exhaustive"])
        edge_ids, node_ids = set(), set()
        for page in range(first["page_count"]):
            result = make_test_graph_view(network, page)
            view = result["view"]
            ids = {n["id"] for n in view["nodes"]}
            edges = {e["id"] for e in view["edges"]}
            self.assertFalse(edge_ids & edges)
            self.assertTrue(all(e["source"] in ids and e["target"] in ids for e in view["edges"]))
            self.assertLessEqual(len(ids), 400)
            edge_ids.update(edges)
            node_ids.update(ids)
        self.assertEqual(edge_ids, set(network.edges))
        self.assertEqual(node_ids, set(network.nodes))
        with self.assertRaises(MatrixSourceError):
            make_test_graph_view(network, first["page_count"])

    def test_empty_and_isolated_only(self):
        self.assertEqual(make_test_graph_view(synthetic_network(0, []))["view"]["nodes"], [])
        network = synthetic_network(801, [])
        first = make_test_graph_view(network)
        self.assertEqual(first["page_count"], 3)
        self.assertEqual(len(make_test_graph_view(network, 2)["view"]["nodes"]), 1)
        for page in (-1, True):
            with self.assertRaises(MatrixSourceError):
                make_test_graph_view(network, page)

    def test_source_binding_and_stale_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tests.csv"
            path.write_bytes(FIXTURE.read_bytes())
            with patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None)):
                snapshot = resolve_matrix_source(path, header_mode="present")
                column = snapshot["columns"][1]["id"]
                payload = {"source": snapshot["source"], "column_id": column, "rules": RULES, "page": 0}
                result = request_test_graph_view(path, payload, header_mode="present")
                index = build_test_index(snapshot, column)
                network = build_dataset_test_network(index, RULES)
                self.assertEqual(result["graph_id"], network.graph_id)
                self.assertEqual(set(result["inspector"]["edges"]), set(network.edges))
                with self.assertRaises(MatrixSourceError):
                    request_test_graph_view(path, {**payload, "page": True}, header_mode="present")
                path.write_text("record_id,test_instances\nchanged,[]\n", encoding="utf-8")
                with self.assertRaises(MatrixSourceChanged):
                    request_test_graph_view(path, payload, header_mode="present")


if __name__ == "__main__":
    unittest.main()
