"""STN-11: source-bound row and occurrence selection for matrix/network sync."""
from .matrix_owner import MatrixSourceError, resolve_matrix_source
from .structured_test_identity import build_test_index, _binding, _digest
from .structured_test_network import _network_rules
from .structured_test_relationships import _endpoint, iter_test_relationships
from .structured_test_match_graph import _project_row

SCHEMA = "ml-lab.structured-test-selection-graph@1"


def build_selection_graph(index, rules, *, row_id, occurrence_id=None, page=0):
    if (not isinstance(row_id, str) or not row_id or
            (occurrence_id is not None and (not isinstance(occurrence_id, str) or not occurrence_id))
            or type(page) is not int or page < 0):
        raise MatrixSourceError("Invalid source selection")
    if row_id not in dict(index.list_rows):
        raise MatrixSourceError("Selected row is not a valid test-list source row")
    rules = _network_rules(rules)
    revision = "test-network:" + _digest([_binding(index.source), index.column["id"], rules])
    nodes = {n.occurrence_id: _endpoint(n, index) for t, group in index.by_type.items()
             if t is not None for n in group if n.row_id == row_id}
    if occurrence_id is not None and occurrence_id not in nodes:
        raise MatrixSourceError("Occurrence does not belong to the selected source row")
    edges = ([e for e in iter_test_relationships(index, rules) if e["source"]["row_id"] == row_id]
             if rules else [])
    marked_nodes = {occurrence_id} if occurrence_id is not None else set()
    projection = _project_row(index, row_id, nodes, edges, marked_nodes, set(), revision, page)
    return {"schema": SCHEMA, "graph_id": revision, "source": index.source, "column": index.column,
            "rules": rules, "occurrence_id": occurrence_id, **projection}


def request_test_selection_graph(path, payload, *, header_mode="auto", collection_manifest=None):
    if (not isinstance(payload, dict) or set(payload) !=
            {"source", "column_id", "rules", "row_id", "occurrence_id", "page"}
            or not isinstance(payload["source"], dict) or not isinstance(payload["column_id"], str)
            or not payload["column_id"]):
        raise MatrixSourceError("An exact source, column and row selection are required")
    rules = _network_rules(payload["rules"])
    snapshot = resolve_matrix_source(path, expected_source=payload["source"], header_mode=header_mode,
                                     collection_manifest=collection_manifest)
    index = build_test_index(snapshot, payload["column_id"])
    return build_selection_graph(index, rules, row_id=payload["row_id"],
                                 occurrence_id=payload["occurrence_id"], page=payload["page"])
