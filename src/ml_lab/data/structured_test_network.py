"""STN-04: combined test-type network with source-occurrence traceability.

The network is a directed union of observed occurrence edges. Components use
weak connectivity. A path in this union need not occur in any source record.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _digest, _page, _binding
from .structured_test_relationships import _validate_rules, iter_test_relationships


@dataclass
class DatasetTestNetwork:
    graph_id: str
    source: dict
    source_rows: int
    column: dict
    rules: list
    nodes: dict
    edges: dict
    components: dict
    edge_occurrence_count: int
    unidentified_occurrences: int
    diagnostics: dict

    def summary(self):
        return {"source_rows": self.source_rows, "types": len(self.nodes),
                "directed_edges": len(self.edges), "edge_occurrences": self.edge_occurrence_count,
                "weak_components": len(self.components),
                "isolated_types": sum(node["isolated"] for node in self.nodes.values()),
                "unidentified_occurrences": self.unidentified_occurrences, "diagnostics": self.diagnostics}


def _network_rules(rules):
    if not isinstance(rules, list):
        raise MatrixSourceError("An explicit relationship rule list is required")
    if rules:
        _validate_rules(rules)
    return sorted(rules, key=lambda rule: json.dumps(rule, sort_keys=True, ensure_ascii=True))


def _edge_id(source_type, target_type, kind, field):
    return "network-edge:" + _digest([source_type, target_type, kind, field])


def build_dataset_test_network(index, rules):
    """Aggregate only source-observed edges; keep isolated test types."""
    rules = _network_rules(rules)
    graph_id = "test-network:" + _digest([_binding(index.source), index.column["id"], rules])
    nodes = {key: {**value, "isolated": True} for key, value in index.types.items()}
    parents = {key: key for key in nodes}
    sizes = dict.fromkeys(nodes, 1)

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes[b]

    edges, edge_occurrences = {}, 0
    if rules:
        for occurrence in iter_test_relationships(index, rules):
            source = occurrence["source"]["type_id"]
            target = occurrence["target"]["type_id"]
            kind, field = occurrence["kind"], occurrence["field"]
            key = _edge_id(source, target, kind, field)
            if key not in edges:
                edges[key] = {"edge_id": key, "source_type_id": source, "target_type_id": target,
                              "source_label": nodes[source]["id_text"], "target_label": nodes[target]["id_text"],
                              "source_label_truncated": nodes[source]["id_text_truncated"],
                              "target_label_truncated": nodes[target]["id_text_truncated"], "kind": kind, "field": field, "occurrence_count": 0,
                              "record_count": 0, "_last_row": None}
            edge = edges[key]
            edge["occurrence_count"] += 1
            edge_occurrences += 1
            row = occurrence["source"]["row_id"]
            if edge["_last_row"] != row:
                edge["record_count"] += 1
                edge["_last_row"] = row
            nodes[source]["isolated"] = nodes[target]["isolated"] = False
            union(source, target)
    groups = {}
    for key in nodes:
        groups.setdefault(find(key), []).append(key)
    components = {}
    for members in groups.values():
        members.sort()
        component_id = "test-component:" + _digest(members)
        components[component_id] = {"component_id": component_id, "type_ids": members,
                                    "type_count": len(members), "edge_count": 0,
                                    "occurrence_count": sum(nodes[key]["occurrence_count"] for key in members)}
        for key in members:
            nodes[key]["component_id"] = component_id
    for edge in edges.values():
        del edge["_last_row"]
        component_id = nodes[edge["source_type_id"]]["component_id"]
        edge["component_id"] = component_id
        components[component_id]["edge_count"] += 1
    return DatasetTestNetwork(graph_id=graph_id, source=index.source, source_rows=index.total_rows,
                              column=index.column, rules=rules, nodes=nodes, edges=edges,
                              components=components, edge_occurrence_count=edge_occurrences,
                              unidentified_occurrences=len(index.by_type.get(None, [])), diagnostics=index.diagnostics)


def _public_component(component):
    # Membership is available through the paged nodes view.
    return {key: value for key, value in component.items() if key != "type_ids"}


def network_page(index, network, *, mode, offset, limit, component_id=None, edge_id=None):
    if component_id is not None and component_id not in network.components:
        raise MatrixSourceError("Unknown component in this network")
    if mode == "components":
        items = sorted((_public_component(c) for c in network.components.values()),
                       key=lambda c: (-c["type_count"], c["component_id"]))
    elif mode == "nodes":
        items = sorted((n for n in network.nodes.values()
                        if component_id is None or n["component_id"] == component_id),
                       key=lambda n: (-n["occurrence_count"], n["type_id"]))
    elif mode == "edges":
        items = sorted((e for e in network.edges.values()
                        if component_id is None or e["component_id"] == component_id),
                       key=lambda e: (-e["occurrence_count"], e["edge_id"]))
    elif mode == "edge_occurrences":
        if edge_id not in network.edges:
            raise MatrixSourceError("Unknown edge in this network")
        items = []
        total = 0
        for edge in iter_test_relationships(index, network.rules):
            key = _edge_id(edge["source"]["type_id"], edge["target"]["type_id"], edge["kind"], edge["field"])
            if key != edge_id:
                continue
            if offset <= total < offset + limit:
                items.append(edge)
            total += 1
        if offset > total:
            raise MatrixSourceError("Network offset is outside the result")
        page = {"total": total, "offset": offset, "limit": limit, "items": items,
                "next_offset": offset + limit if offset + limit < total else None,
                "previous_offset": max(0, offset - limit) if offset else None}
    else:
        raise MatrixSourceError("Unknown network view")
    if mode != "edge_occurrences":
        page = _page(items, offset, limit)
    return {"schema": "ml-lab.structured-test-network@1", "mode": mode,
            "graph_id": network.graph_id, "source": network.source, "column": network.column,
            "rules": network.rules, "summary": network.summary(), **page}


def request_dataset_test_network(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]):
        raise MatrixSourceError("An exact source and column ID are required")
    mode = payload.get("mode")
    fields = {"source", "column_id", "rules", "mode", "offset", "limit"}
    if mode in ("nodes", "edges"):
        fields.add("component_id")
    elif mode == "edge_occurrences":
        fields.add("edge_id")
    elif mode != "components":
        raise MatrixSourceError("Unknown network view")
    if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
            or ("component_id" in fields and payload["component_id"] is not None
                and not isinstance(payload["component_id"], str))
            or ("edge_id" in fields and not isinstance(payload["edge_id"], str))):
        raise MatrixSourceError("Invalid network page request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    network = build_dataset_test_network(index, rules)
    return network_page(index, network, mode=mode, offset=payload["offset"], limit=payload["limit"],
                        component_id=payload.get("component_id"), edge_id=payload.get("edge_id"))
