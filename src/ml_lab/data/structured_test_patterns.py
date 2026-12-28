"""STN-06: observed sequences and complete rooted subtrees.

Patterns are built from selected occurrence edges within a source row. The
merged type network is never traversed to infer an observed pattern.
"""
from collections import defaultdict
from itertools import groupby

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _binding, _digest, _page
from .structured_test_network import _network_rules
from .structured_test_relationships import _endpoint, _path_order, iter_test_relationships

SCHEMA = "ml-lab.structured-test-patterns@1"


def _sequence_id(field, types):
    return "test-sequence:" + _digest([field, types])


def _subtree_id(type_id, children):
    # children contains relative source paths and already computed signatures.
    return "test-subtree:" + _digest([type_id, children])


def build_test_patterns(index, rules, *, mode="summary", pattern_id=None, offset=0, limit=20):
    rules = _network_rules(rules)
    graph_id = "test-network:" + _digest([_binding(index.source), index.column["id"], rules])
    by_row = defaultdict(list)
    for type_id, group in index.by_type.items():
        if type_id is not None:
            for node in group:
                by_row[node.row_id].append(node)
    stream = iter_test_relationships(index, rules) if rules else iter(())
    groups = groupby(stream, key=lambda edge: edge["source"]["row_id"])
    pending = next(groups, None)
    sequences, subtrees = {}, {}
    detail_items = []
    detail_count = 0
    member_items = []
    member_count = 0
    members_found = False
    nested = any(rule["kind"] == "nested" for rule in rules)

    def add(store, key, row_id, attributes):
        if key not in store:
            store[key] = {"pattern_id": key, **attributes, "occurrence_count": 0,
                          "record_count": 0, "_last_row": None}
        item = store[key]
        item["occurrence_count"] += 1
        if item["_last_row"] != row_id:
            item["record_count"] += 1
            item["_last_row"] = row_id

    def trace(item):
        nonlocal detail_count
        if offset <= detail_count < offset + limit:
            detail_items.append(item)
        detail_count += 1

    def member(item):
        nonlocal member_count
        if offset <= member_count < offset + limit:
            member_items.append(item)
        member_count += 1

    for row_id, row_number in index.list_rows:
        edges = []
        if pending is not None and pending[0] == row_id:
            edges = list(pending[1])
            pending = next(groups, None)
        nodes = by_row.get(row_id, [])
        endpoints = {n.occurrence_id: _endpoint(n, index) for n in nodes}
        lists = defaultdict(list)
        children = defaultdict(list)
        for edge in edges:
            if edge["kind"] == "sequence":
                lists[(edge["field"], tuple(edge["source_path"]))].append(edge)
            else:
                children[edge["source"]["occurrence_id"]].append(edge["target"])

        # Each run ends at the first missing adjacency. A source list may
        # contain unidentified entries, which split runs.
        for (field, path), links in lists.items():
            following = {e["source"]["occurrence_id"]: e["target"] for e in links}
            targets = {e["target"]["occurrence_id"] for e in links}
            starts = [e["source"] for e in links if e["source"]["occurrence_id"] not in targets]
            for start in starts:
                run = [start]
                while run[-1]["occurrence_id"] in following:
                    run.append(following[run[-1]["occurrence_id"]])
                types = [n["type_id"] for n in run]
                key = _sequence_id(field, types)
                preview = [{"id_text": n["id_text"], "id_text_truncated": n["id_text_truncated"]}
                           for n in run[:8]]
                add(sequences, key, row_id, {"field": field, "length": len(run),
                    "preview": preview, "preview_truncated": len(run) > len(preview)})
                if mode == "sequence_occurrences" and key == pattern_id:
                    trace({"row_id": row_id, "row_number": row_number, "list_path": list(path),
                           "start": run[0], "end": run[-1], "length": len(run)})
                if mode == "sequence_members" and key == pattern_id and not members_found:
                    for position, node in enumerate(run):
                        member({"position": position, "type_id": node["type_id"],
                                "id_text": node["id_text"], "id_text_truncated": node["id_text_truncated"]})
                    members_found = True

        if not nested:
            continue
        signatures, sizes, depths = {}, {}, {}
        # Nested edges always descend in the source path. Iteration avoids
        # recursion limits on deeply nested source data.
        ordered = sorted(nodes, key=lambda n: (-len(n.path), _path_order(n.path)))
        for node in ordered:
            uid = node.occurrence_id
            child_nodes = sorted(children.get(uid, []), key=lambda c: _path_order(c["path"]))
            descriptors = [(c["path"][len(node.path):], signatures[c["occurrence_id"]]) for c in child_nodes]
            key = _subtree_id(node.type_id, descriptors)
            signatures[uid] = key
            sizes[uid] = 1 + sum(sizes[c["occurrence_id"]] for c in child_nodes)
            depths[uid] = max((depths[c["occurrence_id"]] + 1 for c in child_nodes), default=0)
        # Source order makes occurrence and record counts deterministic.
        for node in sorted(nodes, key=lambda n: _path_order(n.path)):
            uid, key = node.occurrence_id, signatures[node.occurrence_id]
            root = endpoints[uid]
            add(subtrees, key, row_id, {"root_type_id": node.type_id, "root_label": root["id_text"],
                "root_label_truncated": root["id_text_truncated"], "node_count": sizes[uid],
                "depth": depths[uid]})
            if mode == "subtree_occurrences" and key == pattern_id:
                trace({"root": root, "node_count": sizes[uid], "depth": depths[uid]})
            if mode == "subtree_members" and key == pattern_id and not members_found:
                stack = [(root, 0)]
                root_path = root["path"]
                while stack:
                    current, depth = stack.pop()
                    member({"relative_path": current["path"][len(root_path):], "depth": depth,
                            "type_id": current["type_id"], "id_text": current["id_text"],
                            "id_text_truncated": current["id_text_truncated"]})
                    child_nodes = sorted(children.get(current["occurrence_id"], []),
                                         key=lambda c: _path_order(c["path"]), reverse=True)
                    stack.extend((c, depth + 1) for c in child_nodes)
                members_found = True
    if pending is not None:
        raise MatrixSourceError("Relationship row is outside the valid source lists")

    def clean(item):
        return {k: v for k, v in item.items() if not k.startswith("_")}

    summary = {"source_rows": index.total_rows, "valid_list_rows": len(index.list_rows),
               "unidentified_occurrences": len(index.by_type.get(None, [])),
               "sequence_patterns": len(sequences), "subtree_patterns": len(subtrees),
               "sequence_occurrences": sum(x["occurrence_count"] for x in sequences.values()),
               "subtree_occurrences": sum(x["occurrence_count"] for x in subtrees.values()),
               "nonleaf_subtree_patterns": sum(x["node_count"] > 1 for x in subtrees.values())}
    if mode in ("summary", "sequences", "subtrees"):
        store = sequences if mode == "sequences" else subtrees if mode == "subtrees" else {}
        items = [clean(item) for item in sorted(store.values(),
                  key=lambda x: (-x["occurrence_count"], -x.get("length", x.get("node_count", 0)), x["pattern_id"]))]
    else:
        store = sequences if mode.startswith("sequence_") else subtrees
        if pattern_id not in store:
            raise MatrixSourceError("Pattern is not present in this source and rule selection")
        if mode.endswith("_members"):
            # Paging is performed while walking the representative.
            if offset > member_count:
                raise MatrixSourceError("Pattern offset is outside the result")
            page = {"items": member_items, "total": member_count, "offset": offset, "limit": limit,
                    "next_offset": offset + limit if offset + limit < member_count else None,
                    "previous_offset": max(0, offset - limit) if offset else None}
        else:
            if offset > detail_count:
                raise MatrixSourceError("Pattern offset is outside the result")
            page = {"items": detail_items, "total": detail_count, "offset": offset, "limit": limit,
                    "next_offset": offset + limit if offset + limit < detail_count else None,
                    "previous_offset": max(0, offset - limit) if offset else None}
        return {"schema": SCHEMA, "mode": mode, "graph_id": graph_id, "source": index.source,
                "column": index.column, "rules": rules, "summary": summary,
                "pattern": clean(store[pattern_id]), **page}
    return {"schema": SCHEMA, "mode": mode, "graph_id": graph_id, "source": index.source,
            "column": index.column, "rules": rules, "summary": summary, **_page(items, offset, limit)}


def request_test_patterns(path, payload, *, header_mode="auto", collection_manifest=None):
    modes = ("summary", "sequences", "subtrees", "sequence_occurrences", "subtree_occurrences",
             "sequence_members", "subtree_members")
    if (not isinstance(payload, dict) or not isinstance(payload.get("source"), dict)
            or not isinstance(payload.get("column_id"), str) or not payload["column_id"]
            or payload.get("mode") not in modes):
        raise MatrixSourceError("An exact source, column ID and pattern view are required")
    mode = payload["mode"]
    detail = mode not in ("summary", "sequences", "subtrees")
    fields = {"source", "column_id", "rules", "mode", "offset", "limit"}
    if detail:
        fields.add("pattern_id")
    if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
            or (mode == "summary" and payload["offset"] != 0)
            or (detail and (not isinstance(payload["pattern_id"], str) or not payload["pattern_id"]))):
        raise MatrixSourceError("Invalid pattern page request")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    return build_test_patterns(index, rules, mode=mode, pattern_id=payload.get("pattern_id"),
                               offset=payload["offset"], limit=payload["limit"])
