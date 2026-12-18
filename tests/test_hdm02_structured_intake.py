"""HDM-02: owner-authorized JSON-in-cell detection and HDM-01 binding."""
from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

import pytest

from pah_shared import validate_hierarchical_matrix, hierarchical_node_path
from ml_lab.data import (inspect_owned_structured_cell, inspect_selected_structured_cell,
                         resolve_matrix_source, MatrixSourceChanged, StructuredCellSelectionError)
from ml_lab.data import hierarchical_intake as intake

FIXTURE = Path(__file__).parent / 'fixtures' / 'hdm00' / 'nested_cells.csv'


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / 'source.csv'
    target.write_bytes(FIXTURE.read_bytes())
    return target


def _cell(snapshot: dict, name: str):
    id_col = snapshot['columns'][0]['id']
    column_id = snapshot['columns'][1]['id']
    row = next(r for r in snapshot['rows'] if r['values'][id_col] == name)
    return row['id'], column_id


def _inspect(path: Path, name: str, *, include_children: bool = False):
    source = resolve_matrix_source(path, header_mode='present')
    row_id, column_id = _cell(source, name)
    result = inspect_owned_structured_cell(path, row_id=row_id, column_id=column_id,
                                           header_mode='present', expected_source=source['source'],
                                           include_children=include_children)
    return result, source


def test_four_events_are_one_cell_and_four_direct_children(tmp_path):
    path = _copy(tmp_path)
    original_file = path.read_bytes()
    result, source = _inspect(path, 'r-events', include_children=True)
    assert result['schema'] == intake.CELL_INSPECTION_SCHEMA
    assert result['status'] == 'parsed' and result['json_kind'] == 'array'
    assert result['source'] == source['source']
    assert result['text_sha256'] == sha256(result['original_text'].encode()).hexdigest()
    assert result['original_text'] == source['rows'][0]['values'][source['columns'][1]['id']]
    assert path.read_bytes() == original_file
    assert source == resolve_matrix_source(path, header_mode='present')  # scalar table remains untouched
    document = result['hierarchical_matrix']
    assert validate_hierarchical_matrix(document) == document
    assert len(document['cells']) == 1 and len(document['nodes']) == 5
    root, *children = document['nodes']
    assert root['kind'] == 'array' and root['child_count'] == 4
    assert [n['segment'] for n in children] == [{'index': i} for i in range(4)]
    assert [n['kind'] for n in children] == ['object'] * 4
    assert [n['child_count'] for n in children] == [6] * 4
    assert [hierarchical_node_path(document, n['id'])['json_pointer'] for n in children] == [f'/{i}' for i in range(4)]
    assert len({n['id'] for n in document['nodes']}) == 5
    assert _inspect(path, 'r-events', include_children=True)[0]['hierarchical_matrix'] == document


def test_default_is_lazy_root_only_and_is_explicitly_opt_in(tmp_path):
    path = _copy(tmp_path)
    result, source = _inspect(path, 'r-events')
    root_only = result['hierarchical_matrix']
    assert len(root_only['nodes']) == 1
    assert root_only['nodes'][0]['child_count'] == 4
    assert root_only['nodes'][0]['children_ref']
    assert 'hierarchical_matrix' not in source  # no implicit conversion
    assert all(col['kind'] == 'text' for col in source['columns'])


def test_irregular_structures_and_json_null_are_not_confused_with_missing(tmp_path):
    path = _copy(tmp_path)
    result, _ = _inspect(path, 'r-mixed', include_children=True)
    assert [n['kind'] for n in result['hierarchical_matrix']['nodes']] == [
        'array', 'object', 'array', 'integer', 'string']
    assert result['hierarchical_matrix']['nodes'][1]['child_count'] == 4
    assert result['hierarchical_matrix']['nodes'][2]['child_count'] == 0
    result, _ = _inspect(path, 'r-null')
    assert result['status'] == 'parsed' and result['json_kind'] == 'null'
    assert result['original_text'] == 'null'
    assert result['hierarchical_matrix']['nodes'][0]['inline_value'] is None
    result, _ = _inspect(path, 'r-array-empty', include_children=True)
    assert result['status'] == 'parsed' and result['hierarchical_matrix']['nodes'][0]['child_count'] == 0
    assert 'children_ref' not in result['hierarchical_matrix']['nodes'][0]


@pytest.mark.parametrize('row_name', ['r-text', 'r-malformed', 'r-duplicate', 'r-nonfinite', 'r-blank'])
def test_invalid_text_preserved_without_repair_or_artificial_null(tmp_path, row_name):
    path = _copy(tmp_path)
    result, source = _inspect(path, row_name)
    assert result['status'] == 'invalid_json'
    assert result['diagnostic']['code'] == 'invalid_json'
    assert isinstance(result['diagnostic']['message'], str)
    assert result['hierarchical_matrix'] is None
    row_id, column_id = _cell(source, row_name)
    row = next(r for r in source['rows'] if r['id'] == row_id)
    assert result['original_text'] == row['values'][column_id]


def test_invalid_selection_and_stale_source_are_rejected(tmp_path):
    path = _copy(tmp_path)
    source = resolve_matrix_source(path, header_mode='present')
    row_id, column_id = _cell(source, 'r-events')
    with pytest.raises(StructuredCellSelectionError):
        inspect_owned_structured_cell(path, row_id='foreign', column_id=column_id, header_mode='present')
    with pytest.raises(StructuredCellSelectionError):
        inspect_owned_structured_cell(path, row_id=row_id, column_id='foreign', header_mode='present')
    with pytest.raises(StructuredCellSelectionError):
        inspect_owned_structured_cell(path, row_id=row_id, column_id=column_id,
                                      header_mode='present', include_children='true')
    path.write_bytes(path.read_bytes() + b'r-added,2,3\n')
    with pytest.raises(MatrixSourceChanged):
        inspect_owned_structured_cell(path, row_id=row_id, column_id=column_id,
                                      header_mode='present', expected_source=source['source'])


def test_strict_nonfinite_float_and_big_integer_preserve_raw_text(tmp_path):
    path = tmp_path / 'source.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'payload'])
        writer.writerow(['overflow', '[1e400]'])
        writer.writerow(['huge', '[9007199254740994]'])
        writer.writerow(['scalar', 'true'])
    source = resolve_matrix_source(path, header_mode='present')
    column = source['columns'][1]['id']
    for idx, status in [(0, 'invalid_json'), (1, 'parsed'), (2, 'parsed')]:
        result = inspect_owned_structured_cell(path, row_id=source['rows'][idx]['id'],
                                               column_id=column, header_mode='present',
                                               expected_source=source['source'], include_children=True)
        assert result['status'] == status
        if idx == 1:
            assert 'inline_value' not in result['hierarchical_matrix']['nodes'][1]
            assert '9007199254740994' in result['original_text']
        if idx == 2:
            assert result['json_kind'] == 'boolean'
            assert result['hierarchical_matrix']['nodes'][0]['inline_value'] is True


def test_keys_are_local_segments_and_unsupported_nul_is_reported(tmp_path):
    path = tmp_path / 'source.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'project/projects/proj1'])
        writer.writerow(['valid', '{"a/b~c": [0], "0": null}'])
        writer.writerow(['nul', '{"a\\u0000b": 5}'])
    source = resolve_matrix_source(path, header_mode='present')
    col_id = source['columns'][1]['id']
    result = inspect_owned_structured_cell(path, row_id=source['rows'][0]['id'],
                                           column_id=col_id, header_mode='present',
                                           include_children=True)
    doc = result['hierarchical_matrix']
    assert doc['nodes'][0]['label'] == 'project/projects/proj1'
    assert [n['label'] for n in doc['nodes'][1:]] == ['a/b~c', '0']
    assert [hierarchical_node_path(doc, n['id'])['json_pointer'] for n in doc['nodes'][1:]] == ['/a~1b~0c', '/0']
    assert doc['nodes'][1]['segment'] == {'key': 'a/b~c'}
    assert doc['nodes'][2]['segment'] == {'key': '0'}
    nul = inspect_owned_structured_cell(path, row_id=source['rows'][1]['id'],
                                        column_id=col_id, header_mode='present',
                                        include_children=True)
    assert nul['status'] == 'unrepresentable_structure'
    assert nul['original_text'] == '{"a\\u0000b": 5}'
    assert nul['hierarchical_matrix'] is None


def test_pinned_dataset_wrapper_respects_owner_selection(monkeypatch, tmp_path):
    path = _copy(tmp_path)
    source = resolve_matrix_source(path, header_mode='present')
    row_id, col_id = _cell(source, 'r-events')
    called = []

    def verified(store, selection, *, expected_source):
        called.append((store, selection, expected_source))
        assert selection == {'approved': True}
        return source

    monkeypatch.setattr(intake, 'resolve_selected_matrix', verified)
    result = inspect_selected_structured_cell('owner-store', {'approved': True},
                                              row_id=row_id, column_id=col_id,
                                              expected_source=source['source'])
    assert called == [('owner-store', {'approved': True}, source['source'])]
    assert result['status'] == 'parsed'


def test_no_eager_fabrication_of_xml_child_relation(tmp_path):
    path = _copy(tmp_path)
    result, source = _inspect(path, 'r-events', include_children=True)
    assert 'child_matrix_ref' not in str(result['hierarchical_matrix'])
    assert 'xml_population_origin' not in result
    assert 'project/projects/proj1' == source['columns'][2]['title']


def test_valid_deep_json_parser_limit_is_not_reported_as_malformed(tmp_path):
    path = tmp_path / 'deep.csv'
    raw = '[' * 20000 + '0' + ']' * 20000
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'payload'])
        writer.writerow(['deep', raw])
    source = resolve_matrix_source(path, header_mode='present')
    result = inspect_owned_structured_cell(
        path, row_id=source['rows'][0]['id'],
        column_id=source['columns'][1]['id'],
        expected_source=source['source'], header_mode='present')
    assert result['status'] == 'parse_resource_error'
    assert result['original_text'] == raw
    assert result['hierarchical_matrix'] is None
