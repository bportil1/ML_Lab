"""HDM-08 ML_Lab owner bridge for explicit, non-destructive projections.

Plan validation and typed row/column identity live in PAH_Shared. ML_Lab
controls which detached artifacts can be used, and never writes a source or
registers a dataset from projection preview/materialization.
"""
from __future__ import annotations

from hashlib import sha256

from .hierarchical_intake import _projection, _strict_json
from .matrix_owner import MatrixSourceError


def hierarchical_projection_operation(artifact: dict, payload: dict) -> dict:
    from pah_shared import (make_hierarchical_projected_child_matrix,
                            locate_hierarchical_projected_cell)
    if not isinstance(payload, dict):
        raise MatrixSourceError('Projection operation requires an object')
    mode = payload.get('mode')
    plan = payload.get('plan')
    if mode == 'projection_preview':
        return make_hierarchical_projected_child_matrix(
            artifact, plan, offset=payload.get('offset', 0), limit=payload.get('limit', 40))
    if mode == 'projection_materialize':
        return make_hierarchical_projected_child_matrix(artifact, plan)
    if mode != 'projection_browse':
        raise MatrixSourceError('Unknown projection operation')
    browse = payload.get('browse')
    if not isinstance(browse, dict) or browse.get('mode') not in ('open', 'children', 'table', 'raw'):
        raise MatrixSourceError('Unknown projected cell browser operation')
    location = locate_hierarchical_projected_cell(
        artifact, plan, root_index=payload.get('root_index'),
        segment=payload.get('row_segment'), column_key=payload.get('column_key'),
        row_id=browse.get('row_id'), column_id=browse.get('column_id'),
        expected_source=browse.get('source'))
    raw = location['json_text']
    parsed = _strict_json(raw)
    hdm = _projection(parsed, source=location['source'], row_id=location['row_id'],
                      column_id=location['column_id'], column_title=payload['column_key'],
                      include_children=False)
    inspected = {'schema': 'ml-lab.structured-cell-inspection@1', 'status': 'parsed',
                 'source': location['source'], 'row_id': location['row_id'],
                 'column_id': location['column_id'], 'column_title': payload['column_key'],
                 'original_text': raw, 'text_sha256': sha256(raw.encode('utf-8')).hexdigest(),
                 'json_kind': location['kind'], 'hierarchical_matrix': hdm,
                 'diagnostic': None,
                 'extraction_provenance': {
                     'original_source': location['original_source'],
                     'original_segments': location['original_segments']}}
    if browse['mode'] == 'open':
        return inspected
    from .hierarchical_view import _browse_parsed_structured_node
    return _browse_parsed_structured_node(inspected, browse, parsed)
