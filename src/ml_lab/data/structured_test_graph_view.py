"""STN-09: frequency-aware PAH_Shared graph projection of the dataset network.

Large networks are paged for the shared renderer. Every edge appears on one
page; isolated nodes are also included. Nodes may occur on multiple pages.
"""
from collections import defaultdict, deque
import json

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index
from .structured_test_network import build_dataset_test_network, _network_rules

SCHEMA = "ml-lab.structured-test-graph-view@1"
# The shared renderer draws at most 450 nodes / 850 edges before summarizing.
# These are presentation page sizes, never limits on the source network.
FULL_NODES, FULL_EDGES = 400, 800
PAGE_EDGES, PAGE_ISOLATED = 180, 400


def _positions(nodes, edges):
    """Deterministic display tiers, including cycles and disconnected nodes."""
    outgoing = defaultdict(list)
    neighbors = defaultdict(set)
    incoming = dict.fromkeys(nodes, 0)
    for edge in edges:
        a, b = edge["source_type_id"], edge["target_type_id"]
        outgoing[a].append(b)
        neighbors[a].add(b)
        neighbors[b].add(a)
        incoming[b] += 1
    remaining = set(nodes)
    positions = {}
    left = 0
    for first in sorted(nodes):
        if first not in remaining:
            continue
        component, queue = set(), deque([first])
        remaining.remove(first)
        while queue:
            node = queue.popleft()
            component.add(node)
            for other in sorted(neighbors[node]):
                if other in remaining:
                    remaining.remove(other)
                    queue.append(other)
        depth = {}
        seeds = sorted(n for n in component if incoming[n] == 0)
        for seed in seeds + sorted(component):
            if seed in depth:
                continue
            depth[seed] = 0
            queue = deque([seed])
            while queue:
                node = queue.popleft()
                for other in sorted(outgoing[node]):
                    if other not in depth:
                        depth[other] = depth[node] + 1
                        queue.append(other)
        tiers = defaultdict(list)
        for node, level in depth.items():
            tiers[level].append(node)
        width = max(map(len, tiers.values()), default=1)
        for level, members in tiers.items():
            for col, node in enumerate(sorted(members)):
                positions[node] = {"x": left + col * 210, "y": level * 150}
        left += width * 210 + 210
    return positions


def make_test_graph_view(network, page=0):
    """Return an explicit exhaustive or paged graph presentation."""
    if type(page) is not int or page < 0:
        raise MatrixSourceError("Invalid graph page")
    all_nodes = network.nodes
    all_edges = network.edges
    full = len(all_nodes) <= FULL_NODES and len(all_edges) <= FULL_EDGES
    if full:
        if page:
            raise MatrixSourceError("Graph page is outside the network")
        node_ids, edges = set(all_nodes), list(all_edges.values())
        page_count = 1
    else:
        edge_ids = sorted(all_edges)
        isolated = sorted(k for k, n in all_nodes.items() if n["isolated"])
        edge_pages = (len(edge_ids) + PAGE_EDGES - 1) // PAGE_EDGES
        isolated_pages = (len(isolated) + PAGE_ISOLATED - 1) // PAGE_ISOLATED
        page_count = edge_pages + isolated_pages
        if page >= page_count:
            raise MatrixSourceError("Graph page is outside the network")
        if page < edge_pages:
            edges = [all_edges[k] for k in edge_ids[page * PAGE_EDGES:(page + 1) * PAGE_EDGES]]
            node_ids = {e[k] for e in edges for k in ("source_type_id", "target_type_id")}
        else:
            start = (page - edge_pages) * PAGE_ISOLATED
            node_ids, edges = set(isolated[start:start + PAGE_ISOLATED]), []
    positions = _positions(node_ids, edges)
    nodes = [{"id": key, "label": all_nodes[key]["id_text"], "kind": "test_type",
              "group": "test", "position": positions[key]} for key in sorted(node_ids)]
    view_edges = []
    for edge in sorted(edges, key=lambda e: e["edge_id"]):
        field = "source list" if edge["field"] is None else json.dumps(edge["field"], ensure_ascii=True)
        view_edges.append({"id": edge["edge_id"], "source": edge["source_type_id"],
            "target": edge["target_type_id"], "kind": edge["kind"], "directed": True,
            "traceable": False, "label": (edge["kind"] + " · " + field)[:240]})

    def overlay(item):
        return {"status": "measured", "metrics": [
            {"name": name, "value": item[name], "unit": unit, "estimator": "source count",
             "status": "measured", "support": item["record_count"]}
            for name, unit in (("occurrence_count", "occurrences"), ("record_count", "rows"))]}

    overlays = {"nodes": {key: overlay(all_nodes[key]) for key in node_ids},
                "edges": {e["edge_id"]: overlay(e) for e in edges}}
    view = {"schema": "pah-shared.graph-view@1", "view_id": "ml-lab-test-network",
            "source_revision": network.graph_id, "graph_role": "observed_test_network",
            "title": "Combined test network", "nodes": nodes, "edges": view_edges,
            "display": {"layout": "recorded", "coverage": {"scope": "exhaustive" if full else "page",
                "total_nodes": len(all_nodes), "total_edges": len(all_edges)}}, "overlays": overlays}
    maxima = {"nodes": {m: max((n[m] for n in all_nodes.values()), default=0)
                         for m in ("occurrence_count", "record_count")},
              "edges": {m: max((e[m] for e in all_edges.values()), default=0)
                         for m in ("occurrence_count", "record_count")}}
    return {"schema": SCHEMA, "graph_id": network.graph_id, "source": network.source,
            "column": network.column, "rules": network.rules, "summary": network.summary(),
            "page": page, "page_count": page_count, "exhaustive": full, "view": view,
            "maxima": maxima, "inspector": {
                "nodes": {key: all_nodes[key] for key in node_ids},
                "edges": {e["edge_id"]: e for e in edges}}}


def request_test_graph_view(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or set(payload) != {"source", "column_id", "rules", "page"}
            or not isinstance(payload["source"], dict)
            or not isinstance(payload["column_id"], str) or not payload["column_id"]
            or type(payload["page"]) is not int or payload["page"] < 0):
        raise MatrixSourceError("Invalid graph view request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    network = build_dataset_test_network(index, rules)
    return make_test_graph_view(network, payload["page"])
