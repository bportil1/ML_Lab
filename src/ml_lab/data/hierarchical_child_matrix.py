"""HDM-07 owner adapter: temporary child DataMatrices from verified extractions.

Only detached artifacts already integrity-checked by PAH_Shared are inputs.
No filesystem access, dataset registration, or implicit export is performed.
"""
from __future__ import annotations

from hashlib import sha256
from typing import Any

from .hierarchical_intake import _projection, _strict_json
from .matrix_owner import MatrixSourceError


def child_matrix_operation(artifact: dict, payload: dict) -> dict:
    """Read a child matrix page, explicitly materialize it, or inspect a typed cell."""
    from pah_shared import make_hierarchical_child_matrix, locate_hierarchical_child_cell
    if not isinstance(payload, dict):
        raise MatrixSourceError('Child DataMatrix operation requires an object')
    mode = payload.get('mode')
    root_index = payload.get('root_index')
    if mode == 'child_preview':
        return make_hierarchical_child_matrix(
            artifact, root_index=root_index, offset=payload.get('offset', 0),
            limit=payload.get('limit', 40))
    if mode == 'child_materialize':
        # Explicit in-memory materialization. It is not a project registration.
        return make_hierarchical_child_matrix(artifact, root_index=root_index)
    if mode != 'child_browse':
        raise MatrixSourceError('Unknown child DataMatrix operation')
    browse = payload.get('browse')
    if not isinstance(browse, dict) or browse.get('mode') not in ('open', 'children', 'table', 'raw'):
        raise MatrixSourceError('Unknown child DataMatrix browse operation')
    location = locate_hierarchical_child_cell(
        artifact, root_index=root_index, segment=payload.get('row_segment'),
        column_key=payload.get('column_key'), row_id=browse.get('row_id'),
        column_id=browse.get('column_id'), expected_source=browse.get('source'))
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
