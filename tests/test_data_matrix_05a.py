"""Cross-owner exchange tests; no network or persisted data mutations."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from ml_lab.data.matrix_exchange import export_working_matrix, decode_working_matrix_export
from ml_lab.data.xml_null_export import encode_value, decode_value
from ml_lab.data.table import read_table_page

shared = pytest.importorskip('pah_shared')


def snapshot(values):
    return {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'test', 'revision': 'r1'},
            'columns': [{'id': 'v', 'title': 'Value', 'kind': 'text'},
                        {'id': 'c', 'title': 'Comments', 'kind': 'text'}],
            'rows': [{'id': f'r{i}', 'values': {'v': v, 'c': ''}} for i, v in enumerate(values)] +
                    [{'id': 'absent', 'values': {'c': '{"Value":"path_absent"}'}}],
            'capabilities': {'select': True, 'export': True, 'transform': True}}


def request(s, fmt):
    preview = shared.matrix_workbench_preview(s, {'source': s['source'], 'operations': [], 'page': 0, 'page_size': 1})
    return {'source': s['source'], 'working_source': preview['working_source'], 'operations': [],
            'column_ids': ['c', 'v'], 'row_ids': None, 'format': fmt}


@pytest.mark.parametrize('fmt', ['csv', 'tsv'])
def test_owner_roundtrip_and_xml_token_parity(fmt):
    values = [None, '', r'\N', r'\E', r'\x', '\\', 'NA', 'null', '0', 'a,"b"\r\n\t é', 'x'*200000]
    for value in values:
        assert shared.encode_matrix_value(value) == encode_value(value)
        assert decode_value(shared.encode_matrix_value(value)) == value
    s = snapshot(values); before = deepcopy(s)
    payload = export_working_matrix(s, request(s, fmt))
    result = decode_working_matrix_export(payload)
    assert result['rows'] == s['rows']
    assert [c['id'] for c in result['columns']] == ['c', 'v']
    assert s == before
    assert result['provenance'] == payload['manifest']['provenance']


def test_no_generic_csv_reinterpretation(tmp_path: Path):
    path = tmp_path / 'ordinary.csv'
    path.write_text('value\n\\N\n\\E\n', encoding='utf-8')
    assert read_table_page(path)['rows'] == [[r'\N'], [r'\E']]
    s = snapshot([None, '']); payload = shared.matrix_workbench_export(s, request(s, 'csv'))
    with pytest.raises(ValueError, match='Explicit'):
        decode_working_matrix_export(payload)


def test_reject_checksum_and_shape_mismatch():
    s = snapshot([None, '']); p = export_working_matrix(s, request(s, 'csv'))
    p['text'] += 'extra,record\r\n'
    with pytest.raises(ValueError, match='checksum'):
        decode_working_matrix_export(p)
    p['manifest']['sha256'] = sha256(p['text'].encode()).hexdigest()
    with pytest.raises(ValueError, match='row count'):
        decode_working_matrix_export(p)


def test_working_revision_and_complete_scope_required():
    s = snapshot(['a']); req = request(s, 'csv'); req['working_source']['revision'] = 'stale'
    with pytest.raises(ValueError, match='revision'):
        export_working_matrix(s, req)
    s['data_scope'] = 'window'; s['window'] = {'offset': 0, 'total_filtered_rows': len(s['rows'])}
    with pytest.raises(ValueError, match='complete'):
        export_working_matrix(s, req)


def test_existing_xml_collection_semantics_in_exchange(tmp_path):
    from test_ml_uw_21_null_aware_export import _recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.data.xml_null_export import read_null_aware_collection_table
    original = tmp_path / 'collection.csv'
    materialize_xml_collection(_recipe(tmp_path), original, confirm=True)
    rows = read_null_aware_collection_table(original)
    source_bytes = original.read_bytes()
    columns = [{'id': f'c{i}', 'title': name, 'kind': 'text'}
               for i, name in enumerate(rows[0])]
    s = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'collection',
                                            'revision': sha256(source_bytes).hexdigest()},
         'columns': columns, 'rows': [{'id': f'r{i}', 'values': {c['id']: row[c['title']] for c in columns}}
                                      for i, row in enumerate(rows)],
         'capabilities': {'select': True, 'export': True, 'transform': True}}
    preview = shared.matrix_workbench_preview(s, {'source': s['source'], 'operations': [], 'page': 0, 'page_size': 1})
    req = {'source': s['source'], 'working_source': preview['working_source'], 'operations': [],
           'column_ids': [c['id'] for c in reversed(columns)], 'row_ids': None, 'format': 'tsv'}
    decoded = decode_working_matrix_export(export_working_matrix(s, req))
    assert decoded['rows'] == s['rows']
    assert [c['title'] for c in decoded['columns']] == list(reversed(list(rows[0])))
    assert original.read_bytes() == source_bytes
