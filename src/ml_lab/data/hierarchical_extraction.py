"""HDM-06: owner-authorized, detached structured subtree extraction and reopen.

Extractions are returned to the requester as portable JSON text envelopes. No
source files, project datasets or registration state are modified. Publication,
long-term storage and imported-artifact workflows are separate HDM-09 work.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from .hierarchical_intake import (_projection, _source_id, _strict_json, _token,
                                  inspect_owned_structured_cell)
from .hierarchical_view import _kind, _walk
from .matrix_owner import MatrixSourceError
from ml_lab.structured.adapters.json_data import _unique_json_pairs


class _JsonNumberLexeme:
    """Keep an original JSON numeric token without binary float coercion."""
    __slots__ = ('text',)

    def __init__(self, text: str):
        self.text = text


def _json_with_number_lexemes(raw: str) -> Any:
    # The strict owner parser has already approved the source. Reparse just
    # for the original number spellings, including -0 and decimals/exponents.
    return json.loads(raw, object_pairs_hook=_unique_json_pairs,
                      parse_int=_JsonNumberLexeme, parse_float=_JsonNumberLexeme)


def _serialize_json_lexemes(value: Any) -> str:
    """Iterative JSON writer preserving numeric tokens and original child order."""
    pieces = []
    tasks = [('value', value)]
    while tasks:
        action, item = tasks.pop()
        if action == 'text':
            pieces.append(item)
        elif isinstance(item, _JsonNumberLexeme):
            pieces.append(item.text)
        elif isinstance(item, dict):
            tasks.append(('text', '}'))
            entries = list(item.items())
            for index in range(len(entries) - 1, -1, -1):
                key, child = entries[index]
                tasks.append(('value', child))
                tasks.append(('text', ':'))
                tasks.append(('text', json.dumps(key, ensure_ascii=True)))
                if index:
                    tasks.append(('text', ','))
            tasks.append(('text', '{'))
        elif isinstance(item, list):
            tasks.append(('text', ']'))
            for index in range(len(item) - 1, -1, -1):
                tasks.append(('value', item[index]))
                if index:
                    tasks.append(('text', ','))
            tasks.append(('text', '['))
        else:
            pieces.append(json.dumps(item, ensure_ascii=True, allow_nan=False))
    return ''.join(pieces)


def extract_owned_structured_selection(
    path: str | Path, payload: dict, *, header_mode: str = 'auto',
    collection_manifest: str | Path | None = None,
) -> dict:
    """Reauthorize the exact source and copy *all* descendants for each root.

    Values travel as JSON text, not nested decoded HTTP numbers, preserving
    arbitrary-precision integers when crossing JavaScript transport. Whole-cell
    extraction retains the exact original text. Selected descendants retain
    JSON values and types, but not source whitespace/number lexeme formatting.
    """
    if not isinstance(payload, dict) or payload.get('mode') != 'extract':
        raise MatrixSourceError('Expected an extract request')
    source = payload.get('source')
    row_id, column_id = payload.get('row_id'), payload.get('column_id')
    if not isinstance(source, dict) or not isinstance(row_id, str) or not isinstance(column_id, str):
        raise MatrixSourceError('Exact owner source, row and column bindings are required')
    inspected = inspect_owned_structured_cell(
        path, row_id=row_id, column_id=column_id, expected_source=source,
        header_mode=header_mode, collection_manifest=collection_manifest)
    if inspected['status'] != 'parsed':
        raise MatrixSourceError('The pinned source cell is not a valid hierarchical JSON value')
    try:
        from pah_shared import (canonical_selection_paths, validate_hierarchical_selection,
                                make_hierarchical_extraction)
    except ImportError as exc:
        raise MatrixSourceError('Subtree extraction requires PAH_Shared HDM-06') from exc
    hdm = inspected['hierarchical_matrix']
    pinned = _source_id(inspected['source'])
    recipe = validate_hierarchical_selection(
        payload.get('selection'), expected_source=pinned,
        expected_matrix_id=hdm['matrix_id'],
        expected_cell={'row_id': row_id, 'column_id': column_id})
    original = inspected['original_text']
    parsed = _strict_json(original)
    lexemes = _json_with_number_lexemes(original)
    entries = []
    for root, typed_path in zip(recipe['roots'], canonical_selection_paths(recipe)):
        segments = [{kind: part} for kind, part in typed_path]
        actual_id = _token(pinned, row_id, column_id, segment=['node-path', segments])
        if actual_id != root['node_id']:
            raise MatrixSourceError('Selected node identity does not match the authorized original path')
        value = _walk(parsed, segments)   # rejects nonexistent or incorrectly typed paths
        text = original if not segments else _serialize_json_lexemes(_walk(lexemes, segments))
        label = inspected['column_title'] if not segments else (typed_path[-1][1] if typed_path[-1][0] == 'key' else f'[{typed_path[-1][1]}]')
        entries.append({'json_text': text, 'kind': _kind(value), 'label': label})
    artifact = make_hierarchical_extraction(
        recipe, source_text_sha256='sha256:' + sha256(original.encode('utf-8')).hexdigest(), roots=entries)
    # No file I/O, save/register operation, or mutation occurs beyond the pinned owner read.
    return artifact


def browse_detached_structured_extraction(artifact: dict, payload: dict) -> dict:
    """Reopen a detached root using only artifact contents; never access a source.

    The artifact is treated as untrusted input, verified for integrity, not as a
    filesystem capability. It can be independently inspected after the original
    source has changed or disappeared. HTTP transport of an artifact is a
    temporary HDM-06 workflow, not persistent HDM-09 registration.
    """
    from pah_shared import validate_hierarchical_extraction
    validated = validate_hierarchical_extraction(artifact)
    if not isinstance(payload, dict) or payload.get('mode') not in ('open', 'children', 'table', 'raw'):
        raise MatrixSourceError('Unknown detached extraction browse mode')
    index = payload.get('root_index')
    if type(index) is not int or not (0 <= index < len(validated['roots'])):
        raise MatrixSourceError('Detached extraction root_index does not exist')
    entry = validated['roots'][index]
    derived_source = validated['derived_source']
    if payload.get('source') != derived_source:
        raise MatrixSourceError('Detached browse request source identity mismatch')
    row_id = f'extracted-root-{index}'
    column_id = 'value'
    if payload.get('row_id') != row_id or payload.get('column_id') != column_id:
        raise MatrixSourceError('Detached browse row or column identity mismatch')
    raw = entry['json_text']
    parsed = _strict_json(raw)
    hdm = _projection(parsed, source=derived_source, row_id=row_id,
                      column_id=column_id, column_title=entry['label'], include_children=False)
    inspected = {'schema': 'ml-lab.structured-cell-inspection@1', 'status': 'parsed',
                 'source': derived_source, 'row_id': row_id, 'column_id': column_id,
                 'column_title': entry['label'], 'original_text': raw,
                 'text_sha256': sha256(raw.encode('utf-8')).hexdigest(),
                 'json_kind': entry['kind'], 'hierarchical_matrix': hdm,
                 'diagnostic': None,
                 'extraction_provenance': {'artifact_id': validated['artifact_id'],
                    'source': validated['source'], 'source_matrix_id': validated['matrix_id'],
                    'source_cell': validated['cell'], 'source_node_id': entry['source_node_id'],
                    'source_segments': entry['source_segments']}}
    if payload['mode'] == 'open':
        return inspected
    from .hierarchical_view import _browse_parsed_structured_node
    return _browse_parsed_structured_node(inspected, payload, parsed)
