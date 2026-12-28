"""STN-08: source-bound attribute profiles by test type and incoming context.

Attributes are direct properties of identified objects, excluding @ID.
Containers are counted by shape. Scalar identities preserve JSON types and
exact decimal values. Contexts are selected incoming relationship roles.
"""
from collections import defaultdict
from decimal import Decimal
from itertools import groupby
import json

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import (
    build_test_index, _binding, _digest, _page, _parse, _type_identity, _walk_path,
)
from .structured_test_network import _network_rules
from .structured_test_relationships import _endpoint, _path_order, iter_test_relationships

SCHEMA = "ml-lab.structured-test-attributes@1"
MODES = ("summary", "types", "contexts", "attributes", "values", "occurrences")
LABEL_CHARS = 160


def _context(edge=None):
    if edge is None:
        return {"context_id": "test-context:" + _digest(["entry"]), "kind": "entry",
                "field": None, "source_type_id": None, "source_label": None,
                "source_label_truncated": False}
    source = edge["source"]
    return {"context_id": "test-context:" + _digest(
                [edge["kind"], edge["field"], source["type_id"]]),
            "kind": edge["kind"], "field": edge["field"], "source_type_id": source["type_id"],
            "source_label": source["id_text"], "source_label_truncated": source["id_text_truncated"]}


def _value(value):
    """Return kind, exact scalar identity, display text. Containers lack identity."""
    if value is None:
        kind, identity, label = "null", ["null"], "null"
    elif type(value) is bool:
        kind, identity, label = "boolean", ["boolean", value], json.dumps(value)
    elif isinstance(value, str):
        kind, identity, label = "string", ["string", value], json.dumps(value, ensure_ascii=True)
    elif isinstance(value, Decimal):
        kind, identity, label = "number", [_type_identity(value)[0]], str(value)
    elif isinstance(value, list):
        return "array", None, None
    elif isinstance(value, dict):
        return "object", None, None
    else:
        raise MatrixSourceError("Unsupported JSON attribute value")
    return kind, "test-value:" + _digest(identity), label


def build_attribute_profiles(snapshot, index, rules, *, mode="summary", type_id=None,
                             context_id=None, attribute=None, offset=0, limit=20):
    rules = _network_rules(rules)
    graph_id = "test-network:" + _digest([_binding(index.source), index.column["id"], rules])
    if type_id is not None and type_id not in index.types:
        raise MatrixSourceError("Unknown test type in this source column")
    by_row = defaultdict(list)
    for node in index.by_type.get(type_id, ()) if type_id is not None else ():
        by_row[node.row_id].append(node)
    rows = {r["id"]: r for r in snapshot["rows"]}
    stream = iter_test_relationships(index, rules) if rules else iter(())
    groups = groupby(stream, key=lambda edge: edge["target"]["row_id"])
    pending = next(groups, None)
    contexts, attributes, values = {}, {}, {}
    occurrence_items, occurrence_count = [], 0
    selected_count = 0
    want_attrs = mode in ("attributes", "values")

    def increment(item, row_id):
        item["occurrence_count"] += 1
        if item["_last_row"] != row_id:
            item["record_count"] += 1
            item["_last_row"] = row_id

    for row_id, row_number in index.list_rows:
        incoming = defaultdict(dict)
        if pending is not None and pending[0] == row_id:
            for edge in pending[1]:
                if edge["target"]["type_id"] == type_id:
                    ctx = _context(edge)
                    incoming[edge["target"]["occurrence_id"]][ctx["context_id"]] = ctx
            pending = next(groups, None)
        nodes = sorted(by_row.get(row_id, ()), key=lambda n: _path_order(n.path))
        parsed = None
        for node in nodes:
            node_contexts = incoming.get(node.occurrence_id) or {}
            if not node_contexts:
                ctx = _context()
                node_contexts = {ctx["context_id"]: ctx}
            for key, ctx in node_contexts.items():
                if key not in contexts:
                    contexts[key] = {**ctx, "occurrence_count": 0, "record_count": 0, "_last_row": None}
                increment(contexts[key], row_id)
            if context_id is not None and context_id not in node_contexts:
                continue
            selected_count += 1
            if mode == "occurrences":
                if offset <= occurrence_count < offset + limit:
                    occurrence_items.append(_endpoint(node, index))
                occurrence_count += 1
            if not want_attrs:
                continue
            if parsed is None:
                parsed = _parse(rows[row_id]["values"][index.column["id"]])
            obj = _walk_path(parsed, node.path)
            for name, value in obj.items():
                if name == "@ID":
                    continue
                kind, value_id, text = _value(value)
                if name not in attributes:
                    attributes[name] = {"attribute": name, "present_count": 0, "record_count": 0,
                        "kind_counts": {}, "distinct_scalar_values": set(), "numeric_min": None,
                        "numeric_max": None, "_last_row": None}
                item = attributes[name]
                item["present_count"] += 1
                if item["_last_row"] != row_id:
                    item["record_count"] += 1
                    item["_last_row"] = row_id
                item["kind_counts"][kind] = item["kind_counts"].get(kind, 0) + 1
                if value_id is not None and kind != "null":
                    item["distinct_scalar_values"].add(value_id)
                if kind == "number":
                    if item["numeric_min"] is None or value < item["numeric_min"]:
                        item["numeric_min"] = value
                    if item["numeric_max"] is None or value > item["numeric_max"]:
                        item["numeric_max"] = value
                if mode == "values" and name == attribute and value_id is not None:
                    if value_id not in values:
                        values[value_id] = {"value_id": value_id, "kind": kind, "text": text[:LABEL_CHARS],
                            "text_truncated": len(text) > LABEL_CHARS,
                            "occurrence_count": 0, "record_count": 0, "_last_row": None}
                    increment(values[value_id], row_id)
    if pending is not None:
        raise MatrixSourceError("Relationship row is outside the valid source lists")
    if context_id is not None and context_id not in contexts:
        raise MatrixSourceError("Unknown incoming context for this test type")
    if mode == "values" and attribute not in attributes:
        raise MatrixSourceError("Attribute is absent from the selected occurrences")

    def clean(item):
        return {k: v for k, v in item.items() if not k.startswith("_")}

    if mode == "types":
        items = sorted(index.types.values(), key=lambda t: (-t["occurrence_count"], t["type_id"]))
    elif mode == "contexts":
        items = [clean(x) for x in sorted(contexts.values(),
                 key=lambda x: (-x["occurrence_count"], x["context_id"]))]
    elif mode == "attributes":
        items = []
        for item in sorted(attributes.values(), key=lambda x: (-x["present_count"], x["attribute"])):
            out = clean(item)
            out["distinct_scalar_values"] = len(item["distinct_scalar_values"])
            out["missing_count"] = selected_count - item["present_count"]
            out["numeric_min"] = str(item["numeric_min"]) if item["numeric_min"] is not None else None
            out["numeric_max"] = str(item["numeric_max"]) if item["numeric_max"] is not None else None
            items.append(out)
    elif mode == "values":
        items = [clean(x) for x in sorted(values.values(),
                 key=lambda x: (-x["occurrence_count"], x["value_id"]))]
    else:
        items = []
    if mode == "occurrences":
        if offset > occurrence_count:
            raise MatrixSourceError("Occurrence offset is outside the result")
        page = {"items": occurrence_items, "total": occurrence_count, "offset": offset, "limit": limit,
                "next_offset": offset + limit if offset + limit < occurrence_count else None,
                "previous_offset": max(0, offset - limit) if offset else None}
    else:
        page = _page(items, offset, limit)
    return {"schema": SCHEMA, "mode": mode, "graph_id": graph_id, "source": index.source,
            "column": index.column, "rules": rules, "type_id": type_id, "context_id": context_id,
            "selected_type": index.types.get(type_id),
            "selected_context": clean(contexts[context_id]) if context_id is not None else None,
            "summary": {"source_rows": index.total_rows, "valid_list_rows": len(index.list_rows),
                        "types": len(index.types), "identified_occurrences": sum(
                            t["occurrence_count"] for t in index.types.values()),
                        "selected_occurrences": selected_count}, **page}


def request_attribute_profiles(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]
            or payload.get("mode") not in MODES):
        raise MatrixSourceError("An exact source, column ID and attribute view are required")
    mode = payload["mode"]
    fields = {"source", "column_id", "rules", "mode", "offset", "limit"}
    if mode not in ("summary", "types"):
        fields.add("type_id")
    if mode in ("attributes", "values", "occurrences"):
        fields.add("context_id")
    if mode == "values":
        fields.add("attribute")
    if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
            or (mode == "summary" and payload["offset"] != 0)
            or ("type_id" in fields and (not isinstance(payload["type_id"], str) or not payload["type_id"]))
            or ("context_id" in fields and payload["context_id"] is not None
                and not isinstance(payload["context_id"], str))
            or ("attribute" in fields and not isinstance(payload["attribute"], str))):
        raise MatrixSourceError("Invalid attribute profile request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    return build_attribute_profiles(snapshot, index, rules, mode=mode, type_id=payload.get("type_id"),
        context_id=payload.get("context_id"), attribute=payload.get("attribute"),
        offset=payload["offset"], limit=payload["limit"])
