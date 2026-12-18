"""HDM-02: opt-in, owner-bound inspection of serialized JSON matrix cells.

Nothing here automatically converts CSV/TSV text into a scientific sample or
modifies table-v1. The owner must supply an already authorized source path or
pinned dataset selection; all source identities are checked during resolution.
HDM-03 will define an independently paginated child navigation protocol.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from .matrix_owner import MatrixSourceError, resolve_matrix_source, resolve_selected_matrix
from ml_lab.structured.adapters.json_data import _kind
from ml_lab.structured.object import _reject_json_constant, _unique_json_pairs


CELL_INSPECTION_SCHEMA = 'ml-lab.structured-cell-inspection@1'
_SAFE_INTEGER = 2**53 - 1


class StructuredCellSelectionError(MatrixSourceError):
    """Selected row/column does not belong to this authoritative matrix."""


def _source_id(source: dict) -> dict:
    return {key: source[key] for key in ('owner', 'artifact_id', 'revision')}


def _token(source: dict, row_id: str, column_id: str, *, segment: object) -> str:
    # These tokens have no filesystem paths or read permissions. A future owner
    # resolver must reauthorize the source and verify its revision and selection.
    material = json.dumps([source, row_id, column_id, segment],
                          ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return 'ml-lab-hdm:' + sha256(material.encode('utf-8')).hexdigest()


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('JSON number is outside finite floating-point range')
    return number


def _strict_json(value: str) -> Any:
    # Reuse ML_Lab's existing adapter's policies: duplicate object keys and
    # JavaScript-only NaN/Infinity constants are never silently accepted.
    return json.loads(value, object_pairs_hook=_unique_json_pairs,
                      parse_constant=_reject_json_constant, parse_float=_finite_float)


def _node_value(node: dict, value: Any) -> None:
    # Owner-held originals are authoritative. Avoid lossy or nonportable JSON
    # inline representations for huge integers; their identity still resolves.
    if value is None or type(value) is bool or type(value) is str:
        node['inline_value'] = value
    elif type(value) is int and abs(value) <= _SAFE_INTEGER:
        node['inline_value'] = value
    elif type(value) is float and math.isfinite(value):
        node['inline_value'] = value


def _descriptor(*, node_id: str, parent_id: str | None, label: str,
                value: Any, source: dict, row_id: str, column_id: str,
                segment: dict | None = None, path: list[dict] | None = None) -> dict:
    kind = _kind(value)
    if path is None:
        path = []
    node: dict = {'id': node_id, 'parent_id': parent_id, 'label': label, 'kind': kind}
    if segment is not None:
        node['segment'] = segment
    if kind in ('object', 'array'):
        node['child_count'] = len(value)
        if value:
            node['children_ref'] = _token(source, row_id, column_id,
                                          segment=['children-path', path])
    else:
        _node_value(node, value)
    return node


def _projection(value: Any, *, source: dict, row_id: str, column_id: str,
                column_title: str, include_children: bool) -> dict:
    try:
        from pah_shared import (HIERARCHICAL_DATAMATRIX_SCHEMA,
                                validate_hierarchical_matrix)
    except ImportError as exc:
        raise MatrixSourceError('Structured cells require PAH_Shared HDM-01 contract') from exc
    contract_source = _source_id(source)
    root_id = _token(contract_source, row_id, column_id, segment=['node-path', []])
    nodes = [_descriptor(node_id=root_id, parent_id=None, label=column_title,
                         value=value, source=contract_source, row_id=row_id,
                         column_id=column_id, path=[])]
    if include_children:
        if isinstance(value, dict):
            children = (({'key': key}, key, child) for key, child in value.items())
        elif isinstance(value, list):
            children = (({'index': index}, f'[{index}]', child)
                        for index, child in enumerate(value))
        else:
            children = ()
        for segment, label, child in children:
            if '\x00' in label:
                raise ValueError('JSON object key contains NUL and is not representable in HDM-01')
            nodes.append(_descriptor(
                node_id=_token(contract_source, row_id, column_id,
                               segment=['node-path', [segment]]), parent_id=root_id,
                label=label, value=child, segment=segment, source=contract_source,
                row_id=row_id, column_id=column_id, path=[segment],
            ))
    return validate_hierarchical_matrix({
        'schema': HIERARCHICAL_DATAMATRIX_SCHEMA,
        'source': contract_source,
        'matrix_id': 'owner-matrix:' + source['revision'],
        'cells': [{'row_id': row_id, 'column_id': column_id,
                   'state': 'present',
                   'root_id': root_id,
                   'source_ref': _token(contract_source, row_id, column_id,
                                        segment=['cell'])}],
        'nodes': nodes,
    }, expected_source=contract_source)


def _inspect_snapshot(snapshot: dict, *, row_id: str, column_id: str,
                      include_children: bool) -> dict:
    """Only call with an owner-resolved snapshot; never from untrusted HTTP JSON."""
    if not isinstance(row_id, str) or not isinstance(column_id, str):
        raise StructuredCellSelectionError('An exact row ID and column ID are required')
    column = next((c for c in snapshot['columns'] if c['id'] == column_id), None)
    row = next((r for r in snapshot['rows'] if r['id'] == row_id), None)
    if row is None or column is None:
        raise StructuredCellSelectionError('Row or column does not exist in owner source')
    if column_id not in row['values']:
        # This would be distinct from JSON null, though ordinary CSV/TSV rows
        # are complete under the existing owner parser.
        return {'schema': CELL_INSPECTION_SCHEMA, 'status': 'absent',
                'source': snapshot['source'], 'row_id': row_id,
                'column_id': column_id, 'original_text': None,
                'hierarchical_matrix': None,
                'diagnostic': {'code': 'absent_cell', 'message': 'Cell is absent'}}
    raw = row['values'][column_id]
    result = {'schema': CELL_INSPECTION_SCHEMA, 'status': 'unparsed',
              'parse_policy': 'explicit-strict-json',
              'source': dict(snapshot['source']), 'row_id': row_id,
              'column_id': column_id, 'column_title': column['title'],
              'original_text': raw,
              'text_sha256': sha256(raw.encode('utf-8')).hexdigest() if isinstance(raw, str) else None,
              'hierarchical_matrix': None, 'diagnostic': None}
    if not isinstance(raw, str):
        result['status'] = 'source_null' if raw is None else 'unsupported_source_value'
        result['diagnostic'] = {'code': result['status'],
                                'message': 'The source value is not JSON text'}
        return result
    try:
        parsed = _strict_json(raw)
    except RecursionError as exc:
        # Python's current JSON parser cannot load every valid deeply nested
        # document. This is a runtime limitation, not malformed source data.
        result['status'] = 'parse_resource_error'
        result['diagnostic'] = {'code': 'parse_resource_error', 'message': str(exc)}
        return result
    except (ValueError, TypeError, UnicodeError, OverflowError) as exc:
        # Modern Python may impose an integer conversion digit limit; report
        # the parser's resource failure without calling valid JSON malformed.
        resource_limit = 'integer string conversion' in str(exc) and 'limit' in str(exc)
        code = 'parse_resource_error' if resource_limit else 'invalid_json'
        result['status'] = code
        result['diagnostic'] = {'code': code, 'message': str(exc)}
        return result
    result['json_kind'] = _kind(parsed)
    try:
        result['hierarchical_matrix'] = _projection(
            parsed, source=snapshot['source'], row_id=row_id,
            column_id=column_id, column_title=column['title'],
            include_children=include_children)
    except ValueError as exc:
        # Valid JSON is not necessarily representable by this HDM contract;
        # do not conflate incompatible structure with invalid JSON syntax.
        result['status'] = 'unrepresentable_structure'
        result['diagnostic'] = {'code': 'unrepresentable_structure', 'message': str(exc)}
        return result
    result['status'] = 'parsed'
    return result


def inspect_owned_structured_cell(
    path: str | Path, *, row_id: str, column_id: str,
    expected_source: dict | None = None, collection_manifest: str | Path | None = None,
    header_mode: str = 'auto', include_children: bool = False,
) -> dict:
    """Inspect one explicitly selected CSV/TSV cell without changing its value.

    The caller must have authorized ``path`` via ML_Lab's existing project
    boundary. ``expected_source`` should be pinned after the first open, so
    subsequent inspections reject stale files. Embedded JSON children are
    *not* inferred from column names or from unverified XML row links.
    """
    if type(include_children) is not bool:
        raise StructuredCellSelectionError('include_children must be boolean')
    snapshot = resolve_matrix_source(path, expected_source=expected_source,
                                     collection_manifest=collection_manifest,
                                     header_mode=header_mode)
    return _inspect_snapshot(snapshot, row_id=row_id, column_id=column_id,
                             include_children=include_children)


def inspect_selected_structured_cell(
    store: Any, selection: dict, *, row_id: str, column_id: str,
    expected_source: dict | None = None, include_children: bool = False,
) -> dict:
    """Inspect a pinned project dataset through ML_Lab's existing selection gate."""
    if type(include_children) is not bool:
        raise StructuredCellSelectionError('include_children must be boolean')
    snapshot = resolve_selected_matrix(store, selection, expected_source=expected_source)
    return _inspect_snapshot(snapshot, row_id=row_id, column_id=column_id,
                             include_children=include_children)
