"""HDM-06: verified signed-source extraction and detached browse endpoint."""
from __future__ import annotations

import re
from pathlib import Path

import pytest


def test_signed_extraction_and_detached_reopen_route(tmp_path):
    pytest.importorskip('flask')
    from flask import Flask
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.data.matrix_owner import resolve_matrix_source
    fixture = Path(__file__).parent / 'fixtures' / 'hdm00' / 'nested_cells.csv'
    source_path = tmp_path / 'source.csv'
    source_path.write_bytes(fixture.read_bytes())
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='hdm_test', experiment_project_root=tmp_path),
                           url_prefix='/module')
    client = app.test_client()
    html = client.post('/module/data', data={'paths': str(source_path)}).get_data(as_text=True)
    source_url = re.search(r'href="([^"]+/data/source/[^"/]+)"', html).group(1).replace('&amp;', '&')
    matrix_page = client.get(source_url + '/matrix')
    assert matrix_page.status_code == 200
    for required in ('hierarchical-matrix-browser', 'data-hierarchy-url=',
                     'hierarchical_matrix_viewer.mjs', 'hierarchical_matrix_viewer.css'):
        assert required.encode() in matrix_page.data
    for asset in ('hierarchical_matrix_viewer.mjs', 'hierarchical_matrix_viewer.css'):
        response = client.get('/module/pah-shared/' + asset)
        assert response.status_code == 200
        assert 'no-store' in response.headers['Cache-Control']
    assert client.get('/module/pah-shared/invalid-hdm.mjs').status_code == 404
    snapshot = resolve_matrix_source(source_path)
    row_id = snapshot['rows'][0]['id']
    column_id = snapshot['columns'][1]['id']
    req = {'mode': 'open', 'source': snapshot['source'], 'row_id': row_id, 'column_id': column_id}
    endpoint = source_url + '/matrix/hierarchy'
    response = client.post(endpoint, json=req)
    assert response.status_code == 200 and response.get_json()['status'] == 'parsed'
    assert response.headers['Cache-Control'] == 'private, no-store'
    root = response.get_json()['hierarchical_matrix']['nodes'][0]
    p = dict(req, mode='children', node_id=root['id'], segments=[], offset=0, limit=2)
    assert len(client.post(endpoint,json=p).get_json()['items']) == 2
    from pah_shared import HIERARCHICAL_SELECTION_SCHEMA
    recipe = {'schema': HIERARCHICAL_SELECTION_SCHEMA,
              'source': response.get_json()['hierarchical_matrix']['source'],
              'matrix_id': response.get_json()['hierarchical_matrix']['matrix_id'],
              'cell': {'row_id': row_id, 'column_id': column_id},
              'mode':'complete_subtree', 'roots':[{'node_id':root['id'], 'segments':[]}]}
    selected = dict(req, mode='selection_preview',selection=recipe, sample_limit=3)
    preview = client.post(endpoint,json=selected)
    assert preview.status_code == 200
    assert preview.get_json()['totals']['included_record_nodes'] == 4
    assert preview.get_json()['scope'] == 'whole_cell_read_only'
    assert preview.headers['Cache-Control'] == 'private, no-store'
    extracted = client.post(endpoint,json={**req,'mode':'extract','selection':recipe})
    assert extracted.status_code == 200
    artifact = extracted.get_json()
    assert artifact['schema'] == 'pah-shared.hierarchical-subtree-extract@1'
    assert extracted.headers['Cache-Control'] == 'private, no-store'
    derived = {'mode':'detached','artifact':artifact,'browse':{
        'mode':'open','root_index':0,'source':artifact['derived_source'],
        'row_id':'extracted-root-0','column_id':'value'}}
    detached_response=client.post(endpoint,json=derived)
    assert detached_response.status_code == 200
    assert detached_response.get_json()['status'] == 'parsed'
    changed=dict(artifact);changed['artifact_id']='forged'
    assert client.post(endpoint,json={**derived,'artifact':changed}).status_code == 400
    assert client.post(endpoint, json={**selected, 'selection':{**recipe,'matrix_id':'foreign'}}).status_code == 400
    assert client.post('/module/data/source/forged/matrix/hierarchy', json=req).status_code == 404
    assert client.post(endpoint, json={**p, 'node_id': 'forged'}).status_code == 400
    before = source_path.read_bytes()
    assert client.post(endpoint, json=p).status_code == 200
    assert source_path.read_bytes() == before
    source_path.write_bytes(before + b'row-added,{},x\n')
    assert client.post(endpoint, json=req).status_code == 409
    assert client.post(endpoint,json={**req,'mode':'extract','selection':recipe}).status_code == 409
    assert client.post(endpoint,json=derived).status_code == 200
