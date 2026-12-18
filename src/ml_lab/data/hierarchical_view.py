"""HDM-04: read-only owner page, table and raw views for structured cells.

The caller must first authorize the source path using ML_Lab's existing signed
path boundary. Every request rereads the authoritative snapshot with its pinned
source revision; client paths are revalidated from the exact cell root.
No JSON transformations or dataset publication occur here.
"""
from __future__ import annotations

from itertools import islice
import json
from pathlib import Path
from typing import Any

from .hierarchical_intake import (
    _descriptor, _source_id, _strict_json, _token, inspect_owned_structured_cell,
)
from .matrix_owner import MatrixSourceError


CHILDREN_SCHEMA = 'pah-shared.hierarchical-children-page@1'
TABLE_SCHEMA = 'ml-lab.hierarchical-table-page@1'
RAW_SCHEMA = 'ml-lab.hierarchical-raw@1'


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise MatrixSourceError(f'{name} must be an integer >= {minimum}')
    return value


def _path(value: Any) -> list[dict]:
    if not isinstance(value, list):
        raise MatrixSourceError('segments must be an array of typed path segments')
    segments = []
    for segment in value:
        if not isinstance(segment, dict) or len(segment) != 1:
            raise MatrixSourceError('Each path segment must contain exactly one typed key or index')
        if 'key' in segment and isinstance(segment['key'], str) and '\x00' not in segment['key']:
            segments.append({'key': segment['key']})
        elif 'index' in segment:
            segments.append({'index': _integer(segment['index'], 'index')})
        else:
            raise MatrixSourceError('Invalid structural path segment')
    return segments


def _walk(root: Any, segments: list[dict]) -> Any:
    value = root
    for segment in segments:
        if 'key' in segment and isinstance(value, dict) and segment['key'] in value:
            value = value[segment['key']]
        elif 'index' in segment and isinstance(value, list) and segment['index'] < len(value):
            value = value[segment['index']]
        else:
            raise MatrixSourceError('Selected descendant does not exist in the pinned cell')
    return value


def _kind(value: Any) -> str:
    if isinstance(value, dict): return 'object'
    if isinstance(value, list): return 'array'
    if value is None: return 'null'
    if type(value) is bool: return 'boolean'
    if type(value) is int: return 'integer'
    if type(value) is float: return 'number'
    return 'string'


def _display(value: Any) -> str:
    if isinstance(value, dict): return f'Object · {len(value)} properties'
    if isinstance(value, list): return f'Array · {len(value)} items'
    if value is None: return 'null'
    if value is True: return 'true'
    if value is False: return 'false'
    if isinstance(value, str): return value
    return str(value)


def _entries(value: dict | list, offset: int, limit: int):
    if isinstance(value, dict):
        return ((offset + i, {'key': key}, key, val) for i, (key, val) in
                enumerate(islice(value.items(), offset, offset + limit)))
    return ((i, {'index': i}, f'[{i}]', value[i]) for i in range(offset, min(len(value), offset + limit)))


def browse_owned_structured_cell(
    path: str | Path, payload: dict, *, header_mode: str = 'auto',
    collection_manifest: str | Path | None = None,
) -> dict:
    """Read one owner-verified cell, direct child page, table page or raw node.

    ``path`` must be supplied by a trusted caller, *not* payload. Raw view of
    the root is byte-for-byte the original text; descendant raw is explicitly
    normalized JSON, because string slices are not recorded by HDM-02.
    """
    if not isinstance(payload, dict):
        raise MatrixSourceError('Expected a structured-cell request object')
    mode = payload.get('mode')
    if mode not in ('open', 'children', 'table', 'raw', 'selection_preview', 'extract', 'detached', 'child_preview', 'child_materialize', 'child_browse', 'projection_preview', 'projection_materialize', 'projection_browse'):
        raise MatrixSourceError('Unknown hierarchical viewer operation')
    if mode in ('child_preview', 'child_materialize', 'child_browse'):
        from .hierarchical_child_matrix import child_matrix_operation
        return child_matrix_operation(payload.get('artifact'), payload)
    if mode in ('projection_preview', 'projection_materialize', 'projection_browse'):
        from .hierarchical_projection import hierarchical_projection_operation
        return hierarchical_projection_operation(payload.get('artifact'), payload)
    if mode == 'extract':
        from .hierarchical_extraction import extract_owned_structured_selection
        return extract_owned_structured_selection(
            path, payload, header_mode=header_mode,
            collection_manifest=collection_manifest)
    if mode == 'detached':
        from .hierarchical_extraction import browse_detached_structured_extraction
        inner = payload.get('browse')
        if not isinstance(inner, dict):
            raise MatrixSourceError('Detached browse request must contain browse object')
        return browse_detached_structured_extraction(payload.get('artifact'), inner)
    if mode == 'selection_preview':
        from .hierarchical_selection_preview import preview_owned_structured_selection
        return preview_owned_structured_selection(
            path, payload, header_mode=header_mode,
            collection_manifest=collection_manifest)
    expected_source = payload.get('source')
    if not isinstance(expected_source, dict):
        raise MatrixSourceError('An exact source binding is required')
    row_id, column_id = payload.get('row_id'), payload.get('column_id')
    if not isinstance(row_id, str) or not isinstance(column_id, str):
        raise MatrixSourceError('Exact row and column identities are required')
    result = inspect_owned_structured_cell(
        path, row_id=row_id, column_id=column_id,
        expected_source=expected_source, header_mode=header_mode,
        collection_manifest=collection_manifest, include_children=False)
    if mode == 'open' or result['status'] != 'parsed':
        return result
    parsed = _strict_json(result['original_text'])
    return _browse_parsed_structured_node(result, payload, parsed)


def _browse_parsed_structured_node(result: dict, payload: dict, parsed: Any) -> dict:
    """Render a node from a source-checked original or integrity-checked detached root."""
    mode = payload['mode']
    row_id, column_id = result['row_id'], result['column_id']
    document = result['hierarchical_matrix']
    if document is None:
        raise MatrixSourceError('Structured cell has no hierarchical binding')
    segments = _path(payload.get('segments'))
    source = _source_id(result['source'])
    node_id = _token(source, row_id, column_id, segment=['node-path', segments])
    if payload.get('node_id') != node_id:
        raise MatrixSourceError('Node does not match the selected cell and structural path')
    value = _walk(parsed, segments)
    if mode == 'raw':
        return {'schema': RAW_SCHEMA, 'source': result['source'],
                'node_id': node_id, 'exact_original': not segments,
                'text': result['original_text'] if not segments else
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)}
    if not isinstance(value, (dict, list)):
        raise MatrixSourceError('Scalar node has no direct children')
    offset = _integer(payload.get('offset', 0), 'offset')
    limit = _integer(payload.get('limit', 50), 'limit', minimum=1)
    if offset > len(value):
        raise MatrixSourceError('Child offset exceeds collection length')
    total = len(value)
    entries = list(_entries(value, offset, limit))
    next_offset = offset + len(entries) if offset + len(entries) < total else None
    if mode == 'children':
        parent = _descriptor(node_id=node_id, parent_id=None, label='selected',
                             value=value, source=source, row_id=row_id,
                             column_id=column_id, path=segments)
        return {'schema': CHILDREN_SCHEMA, 'source': source,
                'matrix_id': document['matrix_id'], 'parent_id': node_id,
                'children_ref': parent.get('children_ref'), 'offset': offset,
                'total': total, 'next_offset': next_offset,
                'items': [{'position': i, 'node': _descriptor(
                    node_id=_token(source, row_id, column_id, segment=['node-path', segments + [seg]]),
                    parent_id=node_id, label=label, value=child, source=source,
                    row_id=row_id, column_id=column_id, segment=seg, path=segments + [seg])}
                    for i, seg, label, child in entries]}
    # A read-only child *page preview*. The complete child matrix will only be
    # materialized by an explicit HDM-07 operation; never treat page as source.
    records = isinstance(value, list) and all(isinstance(item, dict) for _, _, _, item in entries) and bool(entries)
    if records:
        columns = list(dict.fromkeys(key for _, _, _, item in entries for key in item))
        # Object key union is valid only for this page, not claimed complete.
        rows = [{'id': _token(source, row_id, column_id, segment=['node-path', segments + [seg]]),
                 'label': label, 'cells': [
                     {'state': 'present', 'kind': _kind(child[key]), 'text': _display(child[key])}
                     if key in child else {'state': 'absent', 'kind': None, 'text': '—'}
                     for key in columns]}
                for _, seg, label, child in entries]
        projection = 'records_page'
    else:
        columns = ['Type', 'Value']
        rows = [{'id': _token(source, row_id, column_id, segment=['node-path', segments + [seg]]),
                 'label': label, 'cells': [
                     {'state': 'present', 'kind': 'string', 'text': _kind(child)},
                     {'state': 'present', 'kind': _kind(child), 'text': _display(child)}]}
                for _, seg, label, child in entries]
        projection = 'key_value_page'
    return {'schema': TABLE_SCHEMA, 'source': source, 'parent_id': node_id,
            'offset': offset, 'total': total, 'next_offset': next_offset,
            'projection': projection, 'columns': columns, 'rows': rows,
            'scope': 'page_only_not_materialized'}
