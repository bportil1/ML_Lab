"""Complete owner resolution, revision pinning and non-destructive preview."""
import csv
import json
from pathlib import Path

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (resolve_matrix_source, resolve_selected_matrix, preview_owned_matrix,
                         MatrixSourceChanged, MatrixSourceError, export_working_matrix,
                         decode_working_matrix_export)


def request(preview, **overrides):
    return {**{'source': preview['source'], 'operations': [], 'page': 0, 'page_size': 10}, **overrides}


def values(snapshot):
    return [[r['values'][c['id']] for c in snapshot['columns']] for r in snapshot['rows']]


def test_complete_source_and_pagination_are_distinct(tmp_path):
    path = tmp_path / 'data.csv'
    path.write_text('measurement,group\n' + ''.join(f'{i},a\n' for i in range(10037)))
    original = path.read_bytes()
    p = preview_owned_matrix(path)
    assert len(p['rows']) == 50
    assert p['profile']['coverage'] == {'scope': 'complete', 'row_count': 10037}
    assert p['profile']['columns'][0]['unique_count'] == 10037
    last = preview_owned_matrix(path, request(p, page=1003))
    assert len(last['rows']) == 7
    assert p['source'] == last['source']
    s = resolve_matrix_source(path, expected_source=p['source'])
    assert len(s['rows']) == 10037 and s['rows'][-7:] == last['rows']
    assert path.read_bytes() == original


@pytest.mark.parametrize('suffix,delimiter', [('.csv', ','), ('.tsv', '\t')])
def test_raw_scalar_identity_and_exchange(tmp_path, suffix, delimiter):
    path = tmp_path / ('data' + suffix)
    raw = [['00001', '12345678901234567890.123456789', r'\N', ''],
           ['00002', '0.000000000000000000000001', r'\E', 'NA'],
           ['00003', '1e+50', 'text', 'x' * 200000]]
    with path.open('w', newline='', encoding='utf-8') as handle:
        csv.writer(handle, delimiter=delimiter).writerows([['identifier', 'value', 'token', 'state'], *raw])
    s = resolve_matrix_source(path)
    assert values(s) == raw
    assert s == resolve_matrix_source(path)
    copy = tmp_path / ('copy' + suffix)
    copy.write_bytes(path.read_bytes())
    other = resolve_matrix_source(copy)
    assert other['source']['artifact_id'] != s['source']['artifact_id']
    assert other['rows'][0]['id'] != s['rows'][0]['id']
    p = preview_owned_matrix(path)
    ids = [c['id'] for c in s['columns']][::-1]
    out = export_working_matrix(s, {'source': s['source'], 'working_source': p['working_source'],
                              'operations': [], 'column_ids': ids, 'row_ids': None, 'format': suffix[1:]})
    decoded = decode_working_matrix_export(out)
    assert decoded['rows'] == s['rows']
    assert [c['id'] for c in decoded['columns']] == ids


def test_revision_change_and_forged_request(tmp_path):
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n3,4\n')
    p = preview_owned_matrix(path)
    with pytest.raises(MatrixSourceError, match='Invalid'):
        preview_owned_matrix(path, request(p, snapshot={'rows': []}))
    with pytest.raises(MatrixSourceError, match='Invalid'):
        preview_owned_matrix(path, request(p, path='/not-an-owner-source'))
    with pytest.raises(MatrixSourceError, match='identity'):
        preview_owned_matrix(path, request(p, source=None))
    path.write_text('x,y\n1,2\n9,4\n')
    with pytest.raises(MatrixSourceChanged, match='revision'):
        preview_owned_matrix(path, request(p))
    new = preview_owned_matrix(path)
    assert new['source']['artifact_id'] == p['source']['artifact_id']
    assert new['source']['revision'] != p['source']['revision']


def test_manifest_is_pinned_and_xml_values_preserved(tmp_path):
    from test_ml_uw_21_null_aware_export import _recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.data.xml_null_export import read_null_aware_collection_table
    path = tmp_path / 'collection.csv'
    materialize_xml_collection(_recipe(tmp_path), path, confirm=True)
    s = resolve_matrix_source(path)
    assert values(s) == [list(r.values()) for r in read_null_aware_collection_table(path)]
    assert s['source']['collection_manifest_sha256']
    manifest = path.with_suffix('.csv.collection.json')
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(MatrixSourceChanged):
        resolve_matrix_source(path, expected_source=s['source'])
    current = resolve_matrix_source(path)
    manifest.unlink()
    with pytest.raises(MatrixSourceChanged):
        resolve_matrix_source(path, expected_source=current['source'])


def test_reject_malformed_rows_instead_of_truncating(tmp_path):
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n3\n')
    with pytest.raises(MatrixSourceError, match='record'):
        resolve_matrix_source(path)


def test_headerless_source_keeps_first_observation(tmp_path):
    path = tmp_path / 'data.csv'; path.write_text('1,2\n3,4\n5,6\n')
    s = resolve_matrix_source(path)
    assert s['source']['has_header'] is False
    assert values(s) == [['1', '2'], ['3', '4'], ['5', '6']]


def test_signed_owner_source_rejects_symlink(tmp_path):
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n')
    link = tmp_path / 'alias.csv'; link.symlink_to(path)
    with pytest.raises(MatrixSourceError, match='symlink'):
        resolve_matrix_source(link)


def test_pinned_existing_dataset_resolution(tmp_path):
    from ml_lab.experiments import ExperimentStore
    from ml_lab.experiments.datasets import describe_selection
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n3,4\n')
    store = ExperimentStore(tmp_path)
    selected = describe_selection(store, path)
    s = resolve_selected_matrix(store, selected)
    assert values(s) == [['1', '2'], ['3', '4']]
    path.write_text('x,y\n1,2\n9,4\n')
    with pytest.raises(MatrixSourceChanged):
        resolve_selected_matrix(store, selected)


def test_preview_rejects_source_change_during_read(tmp_path, monkeypatch):
    from ml_lab.data import matrix_owner
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n3,4\n')
    original_read = matrix_owner._regular_bytes
    calls = []
    def replace_after_first_read(p):
        raw = original_read(p)
        if p == path and not calls:
            calls.append(p)
            path.write_text('x,y\n1,2\n5,6\n')
        return raw
    monkeypatch.setattr(matrix_owner, '_regular_bytes', replace_after_first_read)
    with pytest.raises(MatrixSourceChanged, match='during resolution'):
        resolve_matrix_source(path)


def test_signed_route_preview(tmp_path):
    pytest.importorskip('flask')
    import re
    from flask import Flask
    from ml_lab.ui import create_ui_blueprint
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n3,4\n')
    app = Flask(__name__); app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='matrix_test', experiment_project_root=tmp_path), url_prefix='/module')
    client = app.test_client()
    html = client.post('/module/data', data={'paths': str(path)}).get_data(as_text=True)
    source = re.search(r'href="([^"]+/data/source/[^"/]+)"', html).group(1).replace('&amp;', '&')
    url = source + '/matrix/workbench'
    response = client.get(url)
    assert response.status_code == 200 and response.headers['Cache-Control'] == 'no-store'
    p = response.get_json()
    assert client.post(url, json=request(p)).status_code == 200
    assert client.post(url, json=request(p, path=str(tmp_path / 'another.csv'))).status_code == 400
    path.write_text('x,y\n1,2\n9,4\n')
    assert client.post(url, json=request(p)).status_code == 409
    assert client.get('/module/data/source/forged/matrix/workbench').status_code == 404


def test_child_population_uses_explicit_owner_manifest(tmp_path):
    from test_wcs10_recursive_xml_publication import fixture
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.data.xml_null_export import read_null_aware_collection_table
    recipe, _ = fixture(tmp_path, nested=True)
    target = tmp_path / 'collection.csv'
    result = materialize_xml_collection(recipe, target, confirm=True, artifact_project_root=tmp_path)
    manifest = target.with_suffix('.csv.collection.json')
    assert len(result['child_datasets']) >= 2
    for child in result['child_datasets']:
        path = Path(child['path'])
        s = resolve_matrix_source(path, collection_manifest=manifest)
        expected = read_null_aware_collection_table(path, manifest=manifest)
        assert values(s) == [list(row.values()) for row in expected]
        assert '__source_parent_id' in [c['title'] for c in s['columns']]
        assert len(s['rows']) == child['row_count']


def test_invalid_collection_manifest_fails_closed(tmp_path):
    path = tmp_path / 'data.csv'; path.write_text('x,y\n1,2\n')
    manifest = path.with_suffix('.csv.collection.json')
    for content in ('[]', '{"schema":"ml-lab.xml-collection-materialization@1","child_datasets":5}', '{bad'):
        manifest.write_text(content)
        with pytest.raises(MatrixSourceError, match='Invalid collection manifest'):
            resolve_matrix_source(path)
