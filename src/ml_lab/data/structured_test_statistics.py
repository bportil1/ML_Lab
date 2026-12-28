"""STN-05: empirical frequencies and per-record occurrence-network statistics.

All prevalence denominators are explicit. Record structure is measured before
merging test types, so union paths cannot inflate depth or branching.
"""
from __future__ import annotations

from collections import Counter, deque
from itertools import groupby

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _page
from .structured_test_network import build_dataset_test_network, _network_rules
from .structured_test_relationships import iter_test_relationships

SCHEMA = "ml-lab.structured-test-statistics@1"
METRICS = ("nodes", "edges", "components", "depth", "roots", "leaves", "branching_nodes", "unidentified")


def _rate(count, denominator):
    return count / denominator if denominator else None


def _record_metrics(nodes, edges):
    """Measure one source row. Depth is longest directed path in edges for a DAG."""
    outgoing = {node.occurrence_id: set() for node in nodes}
    incoming = {node.occurrence_id: set() for node in nodes}
    edge_count = 0
    for edge in edges:
        source = edge["source"]["occurrence_id"]
        target = edge["target"]["occurrence_id"]
        if source not in outgoing or target not in incoming:
            raise MatrixSourceError("Relationship endpoint is outside its source row")
        outgoing[source].add(target)
        incoming[target].add(source)
        edge_count += 1
    roots = [node for node in outgoing if not incoming[node]]
    leaves = sum(not targets for targets in outgoing.values())
    branching = sum(len(targets) > 1 for targets in outgoing.values())
    seen = set()
    components = 0
    for node in outgoing:
        if node in seen:
            continue
        components += 1
        stack = [node]
        seen.add(node)
        while stack:
            current = stack.pop()
            for neighbor in outgoing[current] | incoming[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
    degrees = {node: len(parents) for node, parents in incoming.items()}
    queue = deque(roots)
    depth = dict.fromkeys(roots, 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in outgoing[node]:
            depth[child] = max(depth.get(child, 0), depth[node] + 1)
            degrees[child] -= 1
            if not degrees[child]:
                queue.append(child)
    cyclic = visited != len(outgoing)
    max_depth = None if cyclic or not outgoing else max(depth.values())
    return {"nodes": len(outgoing), "edges": edge_count, "components": components,
            "depth": max_depth, "depth_status": "cyclic" if cyclic else "empty" if not outgoing else "dag",
            "roots": len(roots), "leaves": leaves, "branching_nodes": branching}


def _histogram_summary(counts):
    n = sum(counts.values())
    if not n:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    ordered = sorted(counts)
    ranks = ((n - 1) // 2, n // 2)
    middle = []
    cumulative = 0
    for value in ordered:
        for rank in ranks:
            if cumulative <= rank < cumulative + counts[value]:
                middle.append(value)
        cumulative += counts[value]
    return {"count": n, "min": ordered[0], "max": ordered[-1],
            "mean": sum(value * count for value, count in counts.items()) / n,
            "median": sum(middle) / 2}


def build_test_statistics(index, rules):
    rules = _network_rules(rules)
    network = build_dataset_test_network(index, rules)
    by_row = {}
    for type_id, group in index.by_type.items():
        for occurrence in group:
            by_row.setdefault(occurrence.row_id, []).append(occurrence)
    edge_stream = iter_test_relationships(index, rules) if rules else iter(())
    groups = groupby(edge_stream, key=lambda edge: edge["source"]["row_id"])
    pending = next(groups, None)
    records = []
    histograms = {metric: Counter() for metric in METRICS}
    identified_rows = linked_rows = cyclic_rows = 0
    for row_id, row_number in index.list_rows:
        occurrences = by_row.get(row_id, [])
        identified = [item for item in occurrences if item.type_id is not None]
        unidentified = len(occurrences) - len(identified)
        row_edges = ()
        if pending is not None and pending[0] == row_id:
            row_edges = pending[1]
        metrics = _record_metrics(identified, row_edges)
        if pending is not None and pending[0] == row_id:
            pending = next(groups, None)
        metrics["unidentified"] = unidentified
        identified_rows += bool(identified)
        linked_rows += bool(metrics["edges"])
        cyclic_rows += metrics["depth_status"] == "cyclic"
        records.append({"row_id": row_id, "row_number": row_number, **metrics})
        for metric in METRICS:
            if metrics[metric] is not None:
                histograms[metric][metrics[metric]] += 1
    # Exhaust the relationship iterator, including rule validation when no
    # source row had edges.
    if pending is not None:
        raise MatrixSourceError("Relationship row is outside the valid source lists")
    valid = len(index.list_rows)
    total_nodes = sum(n["occurrence_count"] for n in network.nodes.values())

    def frequencies(item, denominator):
        return {**item, "record_prevalence": _rate(item["record_count"], index.total_rows),
                "valid_list_prevalence": _rate(item["record_count"], valid),
                "occurrence_share": _rate(item["occurrence_count"], denominator)}

    types = [frequencies(node, total_nodes) for node in network.nodes.values()]
    edges = [frequencies(edge, network.edge_occurrence_count) for edge in network.edges.values()]
    summary = {**network.summary(), "valid_list_rows": valid,
               "excluded_cell_rows": index.total_rows - valid,
               "rows_with_identified_tests": identified_rows, "rows_with_relationships": linked_rows,
               "cyclic_rows": cyclic_rows, "identified_occurrences": total_nodes,
               "metrics": {metric: _histogram_summary(histograms[metric]) for metric in METRICS}}
    return {"graph_id": network.graph_id, "source": index.source, "column": index.column,
            "rules": network.rules, "summary": summary, "types": types, "edges": edges,
            "records": records, "histograms": histograms}


def request_test_statistics(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]):
        raise MatrixSourceError("An exact source and column ID are required")
    mode = payload.get("mode")
    fields = {"source", "column_id", "rules", "mode", "offset", "limit"}
    if mode == "distribution":
        fields.add("metric")
    elif mode not in ("summary", "types", "edges", "records"):
        raise MatrixSourceError("Unknown statistics view")
    if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
            or (mode == "distribution" and payload["metric"] not in METRICS)
            or (mode == "summary" and payload["offset"] != 0)):
        raise MatrixSourceError("Invalid statistics page request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    stats = build_test_statistics(index, rules)
    if mode == "summary":
        items = []
    elif mode == "types":
        items = sorted(stats["types"], key=lambda n: (-n["occurrence_count"], n["type_id"]))
    elif mode == "edges":
        items = sorted(stats["edges"], key=lambda e: (-e["occurrence_count"], e["edge_id"]))
    elif mode == "records":
        items = stats["records"]
    else:
        items = [{"value": value, "rows": count} for value, count in sorted(stats["histograms"][payload["metric"]].items())]
    return {"schema": SCHEMA, "mode": mode, "graph_id": stats["graph_id"], "source": stats["source"],
            "column": stats["column"], "rules": stats["rules"], "summary": stats["summary"],
            **({"metric": payload["metric"]} if mode == "distribution" else {}),
            **_page(items, payload["offset"], payload["limit"])}
