"""STN-10: highlight verified pattern matches in their source occurrence graph.

A type-union path is never used to establish a match. Pattern lookup uses the
STN-06/07 source match indexes, and the display is bound to one source row.
"""
from collections import defaultdict
import json

from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index
from .structured_test_network import _network_rules
from .structured_test_relationships import _endpoint, _path_order, iter_test_relationships
from .structured_test_patterns import build_test_patterns
from .structured_test_motifs import build_test_motifs
from .structured_test_graph_view import _positions, FULL_NODES, FULL_EDGES, PAGE_EDGES, PAGE_ISOLATED

SCHEMA = "ml-lab.structured-test-match-graph@1"
KINDS = ("subtree", "sequence", "path", "fork")


def _highlight(kind, match, edges):
    """Return exact occurrence and relationship IDs belonging to this match."""
    by_pair = {(e["source"]["occurrence_id"], e["target"]["occurrence_id"], e["kind"]): e
               for e in edges}
    nodes, links = set(), set()

    def include(edge):
        nodes.update((edge["source"]["occurrence_id"], edge["target"]["occurrence_id"]))
        links.add(edge["edge_id"])

    if kind == "subtree":
        root = match["root"]["occurrence_id"]
        nodes.add(root)
        children = defaultdict(list)
        for edge in edges:
            if edge["kind"] == "nested":
                children[edge["source"]["occurrence_id"]].append(edge)
        stack = [root]
        while stack:
            uid = stack.pop()
            for edge in children[uid]:
                include(edge)
                stack.append(edge["target"]["occurrence_id"])
    elif kind in ("path", "sequence"):
        start, end = match["start"]["occurrence_id"], match["end"]["occurrence_id"]
        nodes.update((start, end))
        if kind == "path":
            parent = {e["target"]["occurrence_id"]: e for e in edges if e["kind"] == "nested"}
            current = end
            while current != start:
                edge = parent.get(current)
                if edge is None:
                    raise MatrixSourceError("Matched path is not connected in the source")
                include(edge)
                current = edge["source"]["occurrence_id"]
        else:
            following = {e["source"]["occurrence_id"]: e for e in edges if e["kind"] == "sequence"}
            current = start
            while current != end:
                edge = following.get(current)
                if edge is None:
                    raise MatrixSourceError("Matched sequence is not connected in the source")
                include(edge)
                current = edge["target"]["occurrence_id"]
    else:
        root = match["root"]["occurrence_id"]
        nodes.add(root)
        for child in match["children"]:
            edge = by_pair.get((root, child["occurrence_id"], "nested"))
            if edge is None:
                raise MatrixSourceError("Matched fork is not connected in the source")
            include(edge)
    return nodes, links


def build_match_graph(index, rules, *, kind, pattern_id, match_offset=0, page=0):
    if (kind not in KINDS or not isinstance(pattern_id, str) or not pattern_id
            or type(match_offset) is not int or match_offset < 0 or type(page) is not int or page < 0):
        raise MatrixSourceError("Invalid pattern match selection")
    rules = _network_rules(rules)
    builder = build_test_patterns if kind in ("subtree", "sequence") else build_test_motifs
    result = builder(index, rules, mode=kind + "_occurrences", pattern_id=pattern_id,
                     offset=match_offset, limit=1)
    if not result["items"]:
        raise MatrixSourceError("Match offset is outside the pattern")
    match = result["items"][0]
    row_id = match["root"]["row_id"] if kind in ("subtree", "fork") else match["start"]["row_id"]
    nodes = {n.occurrence_id: _endpoint(n, index) for t, group in index.by_type.items()
             if t is not None for n in group if n.row_id == row_id}
    edges = [e for e in iter_test_relationships(index, rules) if e["source"]["row_id"] == row_id]
    marked_nodes, marked_edges = _highlight(kind, match, edges)
    projection = _project_row(index, row_id, nodes, edges, marked_nodes, marked_edges, result["graph_id"], page)
    return {"schema": SCHEMA, "graph_id": result["graph_id"], "source": index.source,
            "column": index.column, "rules": rules, "kind": kind, "pattern": result["pattern"],
            "match_offset": match_offset, "match_count": result["total"], **projection}


def _project_row(index, row_id, nodes, edges, marked_nodes, marked_edges, revision, page):
    # Page by actual edges, prioritizing the match. Include isolated nodes on
    # their own pages. Cross-page endpoints may repeat, and no edge is omitted.
    full = len(nodes) <= FULL_NODES and len(edges) <= FULL_EDGES
    if full:
        if page:
            raise MatrixSourceError("Match graph page is outside the source row")
        visible_nodes, visible_edges, page_count = set(nodes), edges, 1
    else:
        ordered = sorted(edges, key=lambda e: (e["edge_id"] not in marked_edges,
                         not any(e[side]["occurrence_id"] in marked_nodes for side in ("source", "target")),
                         _path_order(e["target"]["path"]), e["kind"]))
        linked = {e[side]["occurrence_id"] for e in edges for side in ("source", "target")}
        isolated = sorted(set(nodes) - linked,
                          key=lambda uid: (uid not in marked_nodes, _path_order(nodes[uid]["path"])))
        pages = [("edges", i) for i in range(0, len(ordered), PAGE_EDGES)]
        isolated_pages = [("isolated", i) for i in range(0, len(isolated), PAGE_ISOLATED)]
        if marked_nodes.intersection(isolated) and not marked_edges:
            pages = isolated_pages + pages
        else:
            pages += isolated_pages
        page_count = len(pages)
        if page >= page_count:
            raise MatrixSourceError("Match graph page is outside the source row")
        category, start = pages[page]
        if category == "edges":
            visible_edges = ordered[start:start + PAGE_EDGES]
            visible_nodes = {e[side]["occurrence_id"] for e in visible_edges for side in ("source", "target")}
        else:
            visible_nodes, visible_edges = set(isolated[start:start + PAGE_ISOLATED]), []

    layout_edges = [{"source_type_id": e["source"]["occurrence_id"],
                     "target_type_id": e["target"]["occurrence_id"]} for e in visible_edges]
    positions = _positions(visible_nodes, layout_edges)
    ordinals = {uid: i + 1 for i, uid in enumerate(sorted(nodes, key=lambda u: _path_order(nodes[u]["path"])))}
    view_nodes = [{"id": uid, "label": (nodes[uid]["id_text"] + " · #" + str(ordinals[uid]))[:240],
                   "kind": "test_occurrence", "group": "occurrence", "position": positions[uid]}
                  for uid in sorted(visible_nodes)]
    view_edges = [{"id": e["edge_id"], "source": e["source"]["occurrence_id"],
                   "target": e["target"]["occurrence_id"], "directed": True, "traceable": False,
                   "kind": e["kind"], "label": (e["kind"] + " · " + json.dumps(e["field"]))[:240]}
                  for e in visible_edges]
    view = {"schema": "pah-shared.graph-view@1", "view_id": "ml-lab-test-match",
            "source_revision": revision, "graph_role": "source_test_occurrences",
            "title": "Source row pattern match", "nodes": view_nodes, "edges": view_edges,
            "display": {"layout": "recorded", "coverage": {"scope": "exhaustive" if full else "page",
                       "total_nodes": len(nodes), "total_edges": len(edges)}},
            "overlays": {"nodes": {}, "edges": {}}}
    return {"row_id": row_id,
            "row_number": next(number for rid, number in index.list_rows if rid == row_id), "page": page, "page_count": page_count,
            "row_nodes": len(nodes), "row_edges": len(edges), "matched_nodes": len(marked_nodes),
            "matched_edges": len(marked_edges), "view": view,
            "inspector": {"nodes": {uid: {**nodes[uid], "matched": uid in marked_nodes} for uid in visible_nodes},
                          "edges": {e["edge_id"]: {**e, "matched": e["edge_id"] in marked_edges}
                                    for e in visible_edges}}}


def request_test_match_graph(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or set(payload) !=
            {"source", "column_id", "rules", "kind", "pattern_id", "match_offset", "page"}
            or not isinstance(payload["source"], dict) or not isinstance(payload["column_id"], str)
            or not payload["column_id"]):
        raise MatrixSourceError("An exact source, column and pattern selection are required")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    return build_match_graph(index, rules, kind=payload["kind"], pattern_id=payload["pattern_id"],
                             match_offset=payload["match_offset"], page=payload["page"])
