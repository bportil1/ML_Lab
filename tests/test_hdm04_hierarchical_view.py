"""HDM-04: direct-child pages, page-only tabular preview, raw and owner binding."""
from __future__ import annotations

from pathlib import Path

import pytest

from pah_shared import HierarchicalMatrixNavigator
from ml_lab.data.hierarchical_intake import inspect_owned_structured_cell
from ml_lab.data.hierarchical_view import browse_owned_structured_cell as browse
from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError, resolve_matrix_source

FIXTURE = Path(__file__).parent / 'fixtures' / 'hdm00' / 'nested_cells.csv'


def _setup(tmp_path, name='r-events'):
    path = tmp_path / 'events.csv'
    path.write_bytes(FIXTURE.read_bytes())
    original = path.read_bytes()
    snapshot = resolve_matrix_source(path, header_mode='present')
    row = next(r for r in snapshot['rows'] if r['values'][snapshot['columns'][0]['id']] == name)
    selection = {'source': snapshot['source'], 'row_id': row['id'],
                 'column_id': snapshot['columns'][1]['id']}
    return path, snapshot, selection, original


def _request(path, selection, mode='open', **kwargs):
    return browse(path, {'mode': mode, **selection, **kwargs}, header_mode='present')


def test_four_event_records_hierarchy_table_and_original_raw(tmp_path):
    path, snapshot, selection, original = _setup(tmp_path)
    inspection = _request(path, selection)
    assert inspection['status'] == 'parsed'
    hdm = inspection['hierarchical_matrix']
    root = hdm['nodes'][0]
    assert root['child_count'] == 4
    children = _request(path, selection, 'children', node_id=root['id'], segments=[], offset=0, limit=2)
    assert children['schema'] == 'pah-shared.hierarchical-children-page@1'
    assert children['next_offset'] == 2 and children['total'] == 4
    assert children['children_ref'] == root['children_ref']
    assert [c['node']['segment'] for c in children['items']] == [{'index': 0}, {'index': 1}]
    second = _request(path, selection, 'children', node_id=root['id'], segments=[], offset=2, limit=2)
    assert [c['position'] for c in second['items']] == [2, 3]
    assert second['next_offset'] is None
    table = _request(path, selection, 'table', node_id=root['id'], segments=[], offset=0, limit=4)
    assert table['scope'] == 'page_only_not_materialized'
    assert table['projection'] == 'records_page' and len(table['rows']) == 4
    assert set(table['columns']) == {f'attribute{i}' for i in range(1, 7)}
    attr6 = table['columns'].index('attribute6')
    assert [row['cells'][attr6]['text'] for row in table['rows']] == ['Array · 1 items'] * 4
    raw = _request(path, selection, 'raw', node_id=root['id'], segments=[])
    assert raw['exact_original'] is True and raw['text'] == inspection['original_text']
    assert path.read_bytes() == original
    assert resolve_matrix_source(path, header_mode='present') == snapshot


def test_shared_navigator_resolves_owner_pages_and_nested_attribute(tmp_path):
    path, _, selection, _ = _setup(tmp_path)
    inspection = _request(path, selection)
    hdm = inspection['hierarchical_matrix']
    def owner(req):
        return _request(path, selection, 'children', node_id=req['parent_id'],
                        segments=req['parent_path'], offset=req['offset'], limit=req['limit'])
    navigator = HierarchicalMatrixNavigator(hdm, expected_source=hdm['source'], resolve_children=owner)
    target = navigator.resolve_path(selection['row_id'], selection['column_id'],
                                    [{'index': 2}, {'key': 'attribute6'}, {'index': 0}], page_size=2)
    assert target['node']['inline_value'] == 'TEST Failed.'
    assert target['path']['json_pointer'] == '/2/attribute6/0'
    assert [x['label'] for x in target['path']['breadcrumbs']][-3:] == ['[2]', 'attribute6', '[0]']
    normalized = _request(path, selection, 'raw', node_id=target['node']['id'],
                          segments=[{'index': 2}, {'key': 'attribute6'}, {'index': 0}])
    assert normalized['exact_original'] is False
    assert normalized['text'] == '"TEST Failed."'


def test_mixed_sparse_preview_and_explicit_null_distinction(tmp_path):
    path, _, selection, _ = _setup(tmp_path, 'r-mixed')
    inspection = _request(path, selection)
    root = inspection['hierarchical_matrix']['nodes'][0]
    table = _request(path, selection, 'table', node_id=root['id'], segments=[], limit=20)
    assert table['projection'] == 'key_value_page'
    assert [r['cells'][0]['text'] for r in table['rows']] == ['object', 'array', 'integer', 'string']
    path2 = tmp_path / 'custom.csv'
    path2.write_text('id,payload\none,"[{""x"":null},{""y"":3}]"\n', encoding='utf-8')
    snap = resolve_matrix_source(path2, header_mode='present')
    selection2 = {'source': snap['source'], 'row_id': snap['rows'][0]['id'],
                  'column_id': snap['columns'][1]['id']}
    root2 = _request(path2, selection2)['hierarchical_matrix']['nodes'][0]
    sparse = _request(path2, selection2, 'table', node_id=root2['id'], segments=[], limit=10)
    assert sparse['columns'] == ['x','y']
    assert [[c['state'] for c in row['cells']] for row in sparse['rows']] == [
        ['present','absent'],['absent','present']]
    assert sparse['rows'][0]['cells'][0]['text'] == 'null'


def test_invalid_paths_identity_and_stale_source_do_not_fallback(tmp_path):
    path, _, selection, _ = _setup(tmp_path)
    root = _request(path, selection)['hierarchical_matrix']['nodes'][0]
    for path_segments in ([{'index': -1}], [{'key': 'index'}], [{'index': 88}],
                          [{'index': 0}, {'key': 'not-a-field'}], [{'index': True}],
                          [{'index': 0}, {'key': 'attribute6'}, {'index': 100}]):
        with pytest.raises(MatrixSourceError):
            _request(path, selection, 'children', node_id='foreign', segments=path_segments)
    with pytest.raises(MatrixSourceError):
        _request(path, selection, 'children', node_id=root['id'], segments=[], offset=-1)
    with pytest.raises(MatrixSourceError):
        _request(path, selection, 'children', node_id=root['id'], segments=[], limit=0)
    with pytest.raises(MatrixSourceError):
        _request(path, selection, 'children', node_id=root['id'], segments=[{'index': 0}])
    path.write_bytes(path.read_bytes()+b'addition,{},x\n')
    with pytest.raises(MatrixSourceChanged):
        _request(path, selection, 'raw', node_id=root['id'], segments=[])


def test_invalid_json_remains_inspectable_diagnostic(tmp_path):
    path, _, selection, original = _setup(tmp_path, 'r-malformed')
    result = _request(path, selection)
    assert result['status'] == 'invalid_json'
    assert result['original_text'] and result['hierarchical_matrix'] is None
    assert path.read_bytes() == original


def test_empty_array_has_zero_children_without_fake_value(tmp_path):
    path, _, selection, original = _setup(tmp_path, 'r-array-empty')
    root = _request(path, selection)['hierarchical_matrix']['nodes'][0]
    assert root['kind'] == 'array' and root['child_count'] == 0
    page = _request(path, selection, 'children', node_id=root['id'], segments=[], limit=20)
    assert page['items'] == [] and page['total'] == 0 and page['next_offset'] is None
    assert page['children_ref'] is None
    assert path.read_bytes() == original
