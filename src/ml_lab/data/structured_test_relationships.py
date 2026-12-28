"""STN-03: explicit, source-bound relationships between test occurrences.

A selected rule establishes edges within one source cell only. Type equality
never creates an edge. Missing IDs and intervening entries are never bridged.
"""
from __future__ import annotations

from collections import Counter

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _digest

SCHEMA = "ml-lab.structured-test-relationships@1"


def _path_order(path):
    return tuple((0, part) if type(part) is int else (1, part) for part in path)


def _possible_relationships(index):
    """Yield candidate (rule, source, target, source path) in source order."""
    nodes = [node for group in index.by_type.values() for node in group if node.type_id is not None]
    nodes.sort(key=lambda node: (node.row_number, _path_order(node.path)))
    lookup = {(node.row_id, node.path): node for node in nodes}
    for target in nodes:
        path = target.path
        # A named field directly on an identified object can contain an
        # identified object or a list of identified objects.
        if len(path) >= 2:
            if type(path[-1]) is str:
                field, parent_path = path[-1], path[:-1]
            elif len(path) >= 3 and type(path[-2]) is str:
                field, parent_path = path[-2], path[:-2]
            else:
                field, parent_path = None, ()
            parent = lookup.get((target.row_id, parent_path))
            if field is not None and parent is not None:
                yield ("nested", field), parent, target, path
        # Only adjacent array positions are candidates. No edge skips an
        # unidentified object, scalar, or missing position.
        if type(path[-1]) is int and path[-1] > 0:
            list_path = path[:-1]
            if not list_path or type(list_path[-1]) is str:
                previous = lookup.get((target.row_id, list_path + (path[-1] - 1,)))
                if previous is not None:
                    field = list_path[-1] if list_path else None
                    yield ("sequence", field), previous, target, list_path


def _rule(key):
    return {"kind": key[0], "field": key[1]}


def _validate_rule(rule):
    if (not isinstance(rule, dict) or set(rule) != {"kind", "field"}
            or rule["kind"] not in ("nested", "sequence")
            or (rule["field"] is not None and type(rule["field"]) is not str)
            or (rule["kind"] == "nested" and rule["field"] is None)):
        raise MatrixSourceError("Choose a nested field or an ordered list rule")
    return rule["kind"], rule["field"]


def _validate_rules(rules):
    if not isinstance(rules, list) or not rules:
        raise MatrixSourceError("Select at least one relationship rule")
    keys = [_validate_rule(rule) for rule in rules]
    if len(set(keys)) != len(keys):
        raise MatrixSourceError("Duplicate relationship rules are not allowed")
    return set(keys)


def _endpoint(node, index):
    test_type = index.types[node.type_id]
    return {"occurrence_id": node.occurrence_id, "type_id": node.type_id,
            "id_text": test_type["id_text"], "id_text_truncated": test_type["id_text_truncated"],
            "row_id": node.row_id, "row_number": node.row_number, "path": list(node.path)}


def iter_test_relationships(index, rules):
    """Yield all selected occurrence edges with their source paths.

    Exhaust the iterator to validate that every selected rule has matches.
    No edge connects different source rows.
    """
    selected = _validate_rules(rules)
    found = set()
    for key, source, target, via in _possible_relationships(index):
        if key not in selected:
            continue
        found.add(key)
        yield {
            "edge_id": "test-edge:" + _digest([key, source.occurrence_id, target.occurrence_id]),
            "kind": key[0], "field": key[1], "source": _endpoint(source, index),
            "target": _endpoint(target, index), "source_path": list(via),
        }
    if found != selected:
        raise MatrixSourceError("A selected rule has no matching source relationships")


def relationship_report(index, *, mode, rules=None, offset=0, limit=20):
    common = {"schema": SCHEMA, "mode": mode, "source": index.source, "column": index.column,
              "unidentified_occurrences": len(index.by_type.get(None, []))}
    if mode == "options":
        counts = Counter(key for key, _, _, _ in _possible_relationships(index))
        keys = sorted(counts, key=lambda key: (key[0], key[1] is not None, key[1] or ""))
        return {**common, "options": [{"rule": _rule(key), "candidate_edges": counts[key]} for key in keys]}
    if mode != "preview":
        raise MatrixSourceError("Unknown relationship report")
    edges = []
    total = records = 0
    last_row = None
    for edge in iter_test_relationships(index, rules):
        if offset <= total < offset + limit:
            edges.append(edge)
        total += 1
        row_id = edge["source"]["row_id"]
        if last_row != row_id:
            records += 1
            last_row = row_id
    if offset > total:
        raise MatrixSourceError("Relationship offset is outside the result")
    return {**common, "rules": rules, "total_edges": total, "record_count": records,
            "offset": offset, "limit": limit, "edges": edges,
            "next_offset": offset + limit if offset + limit < total else None,
            "previous_offset": max(0, offset - limit) if offset else None}


def request_test_relationships(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]):
        raise MatrixSourceError("An exact source and column ID are required")
    mode = payload.get("mode")
    common = {"source", "column_id", "mode"}
    if mode == "options":
        if set(payload) != common:
            raise MatrixSourceError("Invalid relationship options request")
    elif mode == "preview":
        if (set(payload) != common | {"rules", "offset", "limit"}
                or type(payload["offset"]) is not int or payload["offset"] < 0
                or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100):
            raise MatrixSourceError("Invalid relationship preview request")
        _validate_rules(payload["rules"])
    else:
        raise MatrixSourceError("Unknown relationship request")
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    if mode == "options":
        return relationship_report(index, mode=mode)
    return relationship_report(index, mode=mode, rules=payload["rules"],
                               offset=payload["offset"], limit=payload["limit"])
