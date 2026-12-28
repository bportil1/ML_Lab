"""STN-07: recurring partial paths and two-child forks in observed records.

These motifs are projections of actual nested occurrence trees. They are never
mined from the merged type graph. Paths may stop at any descendant. Forks
select two distinct direct children, ignoring other children and array slots.
"""
from collections import defaultdict
from itertools import combinations, groupby

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _binding, _digest, _page
from .structured_test_network import _network_rules
from .structured_test_relationships import _path_order, iter_test_relationships

SCHEMA = "ml-lab.structured-test-motifs@1"
MODES = ("summary", "paths", "forks", "path_occurrences", "fork_occurrences",
         "path_members", "fork_members")


def build_test_motifs(index, rules, *, mode="summary", pattern_id=None,
                      min_rows=2, offset=0, limit=20):
    rules = _network_rules(rules)
    graph_id = "test-network:" + _digest([_binding(index.source), index.column["id"], rules])
    paths, forks, definitions = {}, {}, {}
    detail_items = []
    detail_count = 0

    def detail(item):
        nonlocal detail_count
        if offset <= detail_count < offset + limit:
            detail_items.append(item)
        detail_count += 1

    def count(store, key, row_id, attrs):
        if key not in store:
            store[key] = {"pattern_id": key, **attrs, "occurrence_count": 0,
                          "record_count": 0, "_last_row": None}
        item = store[key]
        item["occurrence_count"] += 1
        if item["_last_row"] != row_id:
            item["record_count"] += 1
            item["_last_row"] = row_id

    def label(type_id):
        item = index.types[type_id]
        return {"type_id": type_id, "id_text": item["id_text"],
                "id_text_truncated": item["id_text_truncated"]}

    def path_root(node):
        key = "test-path:" + _digest(["root", node["type_id"]])
        definitions.setdefault(key, {"previous": None, "type_id": node["type_id"], "field": None})
        return key

    stream = iter_test_relationships(index, rules) if rules else iter(())
    for row_id, group in groupby(stream, key=lambda edge: edge["source"]["row_id"]):
        children = defaultdict(list)
        roots = {}
        for edge in group:
            if edge["kind"] != "nested":
                continue
            source, target = edge["source"], edge["target"]
            roots[source["occurrence_id"]] = source
            children[source["occurrence_id"]].append((edge["field"], target))
        for values in children.values():
            values.sort(key=lambda pair: _path_order(pair[1]["path"]))

        # Start at every observed parent. Extend incrementally so paths do
        # not require copying their full type lists at every traversal step.
        for root in sorted(roots.values(), key=lambda n: _path_order(n["path"])):
            root_key = path_root(root)
            stack = [(root, root_key, 1)]
            while stack:
                current, prefix, length = stack.pop()
                for field, target in reversed(children.get(current["occurrence_id"], ())):
                    key = "test-path:" + _digest([prefix, field, target["type_id"]])
                    definitions.setdefault(key, {"previous": prefix, "type_id": target["type_id"],
                                                 "field": field})
                    size = length + 1
                    if size >= 3:
                        count(paths, key, row_id, {"node_count": size,
                            "start": label(root["type_id"]), "end": label(target["type_id"])})
                        if mode == "path_occurrences" and key == pattern_id:
                            detail({"row_id": row_id, "row_number": root["row_number"],
                                    "start": root, "end": target})
                    stack.append((target, key, size))

        for uid, links in children.items():
            root = roots[uid]
            for (field_a, a), (field_b, b) in combinations(links, 2):
                # Canonicalize the two child roles. Two occurrences of the
                # same type remain two children, even in the same field.
                pair = sorted(((field_a, a["type_id"]), (field_b, b["type_id"])))
                key = "test-fork:" + _digest([root["type_id"], pair])
                count(forks, key, row_id, {"node_count": 3, "root": label(root["type_id"]),
                      "children": [{"field": field, **label(type_id)} for field, type_id in pair]})
                if mode == "fork_occurrences" and key == pattern_id:
                    detail({"row_id": row_id, "row_number": root["row_number"],
                            "root": root, "children": [a, b]})

    def clean(item):
        return {k: v for k, v in item.items() if not k.startswith("_")}

    summary = {"source_rows": index.total_rows, "valid_list_rows": len(index.list_rows),
               "path_patterns": len(paths), "fork_patterns": len(forks),
               "recurring_paths": sum(p["record_count"] >= 2 for p in paths.values()),
               "recurring_forks": sum(p["record_count"] >= 2 for p in forks.values())}
    common = {"schema": SCHEMA, "mode": mode, "graph_id": graph_id, "source": index.source,
              "column": index.column, "rules": rules, "summary": summary, "min_rows": min_rows}
    if mode in ("summary", "paths", "forks"):
        store = paths if mode == "paths" else forks if mode == "forks" else {}
        items = [clean(p) for p in sorted(store.values(),
                 key=lambda p: (-p["occurrence_count"], -p["record_count"], p["pattern_id"]))
                 if p["record_count"] >= min_rows]
        return {**common, **_page(items, offset, limit)}
    store = paths if mode.startswith("path_") else forks
    if pattern_id not in store:
        raise MatrixSourceError("Pattern is not present in this source and rule selection")
    if mode == "path_members":
        members, key = [], pattern_id
        while key is not None:
            entry = definitions[key]
            members.append({"field": entry["field"], **label(entry["type_id"])})
            key = entry["previous"]
        members.reverse()
        page = _page(members, offset, limit)
    elif mode == "fork_members":
        item = store[pattern_id]
        members = [{"field": None, **item["root"]}, *item["children"]]
        page = _page(members, offset, limit)
    else:
        if offset > detail_count:
            raise MatrixSourceError("Pattern offset is outside the result")
        page = {"items": detail_items, "total": detail_count, "offset": offset, "limit": limit,
                "next_offset": offset + limit if offset + limit < detail_count else None,
                "previous_offset": max(0, offset - limit) if offset else None}
    return {**common, "pattern": clean(store[pattern_id]), **page}


def request_test_motifs(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]
            or payload.get("mode") not in MODES):
        raise MatrixSourceError("An exact source, column ID and motif view are required")
    mode = payload["mode"]
    detail = mode not in ("summary", "paths", "forks")
    fields = {"source", "column_id", "rules", "mode", "min_rows", "offset", "limit"}
    if detail:
        fields.add("pattern_id")
    if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
            or type(payload["min_rows"]) is not int or payload["min_rows"] < 1
            or (mode == "summary" and payload["offset"] != 0)
            or (detail and (not isinstance(payload["pattern_id"], str) or not payload["pattern_id"]))):
        raise MatrixSourceError("Invalid motif page request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    return build_test_motifs(index, rules, mode=mode, pattern_id=payload.get("pattern_id"),
                             min_rows=payload["min_rows"], offset=payload["offset"], limit=payload["limit"])
