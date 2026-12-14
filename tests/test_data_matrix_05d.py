"""Owner-backed applied layout and full-source working matrix export."""
import csv
import hashlib
from pathlib import Path

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, finalize_owned_matrix, decode_working_matrix_export,
                         MatrixSourceChanged, MatrixSourceError)


def fixture(tmp_path):
    path = tmp_path / 'matrix.csv'
    path.write_text('measurement,state,identifier\n' + ''.join(f'{i}.5,Active,{i:05d}\n' for i in range(101)))
    return path


def replay(path, preview, ops, page=0):
    return preview_owned_matrix(path, {'source': preview['source'], 'operations': ops,
                                       'page': page, 'page_size': 50})


def request(preview, columns=None):
    return {'source': preview['source'], 'working_source': preview['working_source'],
            'operations': preview['operations'], 'column_ids': columns if columns is not None else
            [c['id'] for c in preview['columns']], 'row_ids': None, 'format': 'csv'}


def test_complete_working_profile_and_final_layout(tmp_path):
    path = fixture(tmp_path)
    original = path.read_bytes()
    p = preview_owned_matrix(path)
    measure, state, identity = [c['id'] for c in p['columns']]
    assert p['profile']['columns'][0]['inferred_statistical_type'] == 'continuous'
    later = replay(path, p, [], page=2)
    ops = [{'op':'set_cells','edits':[
        {'row_id': later['rows'][0]['id'], 'column_id': measure, 'value': 'not numeric'},
        {'row_id': later['rows'][0]['id'], 'column_id': state, 'value': None}]},
           {'op':'rename_column','column_id': identity,'title':'Key'}]
    w = replay(path, p, ops)
    assert w['profile']['source'] == w['working_source']
    assert w['profile']['coverage']['row_count'] == 101 and len(w['rows']) == 50
    assert w['profile']['columns'][0]['inferred_statistical_type'] == 'unspecified'
    assert w['profile']['columns'][1]['null_count'] == 1
    assert w['columns'][2]['id'] == identity
    out = finalize_owned_matrix(path, request(w, [identity, state, measure]))
    decoded = decode_working_matrix_export(out)
    assert [c['title'] for c in decoded['columns']] == ['Key','state','measurement']
    assert len(decoded['rows']) == 101
    assert decoded['rows'][-1]['values'] == {identity: '00100', state: None, measure: 'not numeric'}
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_stale_or_forged_finalization_rejected(tmp_path):
    path = fixture(tmp_path); p = preview_owned_matrix(path); req = request(p)
    for bad in ({**req, 'row_ids': [p['rows'][0]['id']]}, {**req, 'column_ids': []},
                {**req, 'path': str(path)}, {**req, 'snapshot': {}}):
        with pytest.raises(MatrixSourceError):
            finalize_owned_matrix(path, bad)
    with pytest.raises(ValueError, match='Working revision'):
        finalize_owned_matrix(path, {**req,'working_source':p['source']})
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text('measurement,state,identifier\n1,Idle,001\n')
    with pytest.raises(MatrixSourceChanged):
        finalize_owned_matrix(path, req)
    with pytest.raises(MatrixSourceChanged):
        preview_owned_matrix(path, expected_file_sha256=sha)


def test_default_working_http_and_legacy_route(tmp_path):
    pytest.importorskip('flask')
    import re
    from flask import Flask
    from ml_lab.ui import create_ui_blueprint
    path = fixture(tmp_path)
    app = Flask(__name__); app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='matrix_test', experiment_project_root=tmp_path), url_prefix='/module')
    client = app.test_client()
    html = client.post('/module/data', data={'paths': str(path)}).get_data(as_text=True)
    source = re.search(r'href="([^"]+/data/source/[^"/]+)"', html).group(1).replace('&amp;', '&')
    matrix = client.get(source + '/matrix')
    assert matrix.status_code == 200 and b'matrix-working' in matrix.data
    assert b'id="matrix-draft"' not in matrix.data
    assert b'id="matrix-draft"' in client.get(source + '/matrix?legacy=1').data
    for asset in ('matrix_workbench.mjs', 'matrix_editor.mjs', 'matrix_inspector.mjs'):
        response = client.get('/module/pah-shared/' + asset)
        assert response.status_code == 200 and 'no-store' in response.headers['Cache-Control']
    assert client.get('/module/pah-shared/not-allowed.mjs').status_code == 404
    url = source + '/matrix/workbench?sha256=' + hashlib.sha256(path.read_bytes()).hexdigest()
    p = client.get(url).get_json()
    final = source + '/matrix/finalize'
    response = client.post(final, json=request(p))
    assert response.status_code == 200 and response.headers['Cache-Control'] == 'no-store'
    assert len(decode_working_matrix_export(response.get_json())['rows']) == 101
    assert client.post('/module/data/source/forged/matrix/finalize', json=request(p)).status_code == 404
    path.write_text('measurement,state,identifier\n2,Idle,001\n')
    assert client.get(url).status_code == 409
    assert client.post(final, json=request(p)).status_code == 409


def test_actual_owner_workbench_bridge_in_chromium(tmp_path):
    import base64
    import shutil
    from importlib.resources import files
    playwright = pytest.importorskip('playwright.sync_api')
    executable = shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Installed Chromium required; no download attempted')
    path = fixture(tmp_path); original = path.read_bytes(); p = preview_owned_matrix(path)
    measure, state, identity = [c['id'] for c in p['columns']]
    static = files('pah_shared').joinpath('static')
    script = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static/ml_lab_matrix_working.js'
    # Bundle the three actual local ES modules for an inline fixture. No network.
    workbench = static.joinpath('matrix_workbench.mjs').read_text()
    workbench = '\n'.join(line for line in workbench.splitlines() if not line.startswith('import '))
    module = '\n'.join([static.joinpath('matrix_inspector.mjs').read_text(),
                        static.joinpath('matrix_editor.mjs').read_text(), workbench])
    module_url = 'data:text/javascript;base64,' + base64.b64encode(module.encode()).decode()
    final = []
    def dispatch(url, body):
        try:
            if url == '/final':
                result = finalize_owned_matrix(path, body); final.append(result)
            else:
                result = preview_owned_matrix(path, body)
            return {'ok': True, 'status': 200, 'payload': result}
        except ValueError as e:
            return {'ok': False, 'status': 400, 'payload': {'error': str(e)}}
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=['--no-sandbox','--disable-background-networking'])
        try:
            context = browser.new_context(); context.route('**/*', lambda route: route.abort())
            page = context.new_page(); page.expose_function('dispatch', dispatch)
            page.set_content('<section id="matrix-working" data-workbench-url="/preview" data-finalize-url="/final"></section>')
            page.evaluate('''moduleUrl=>{document.querySelector('#matrix-working').dataset.sharedWorkbenchUrl=moduleUrl;
              window.fetch=async(url,options)=>{const r=await dispatch(url,options.body?JSON.parse(options.body):null);return {ok:r.ok,status:r.status,json:async()=>r.payload}};}''', module_url)
            page.add_script_tag(content=script.read_text())
            page.get_by_role('table',name='Working matrix values').locator('td').first.wait_for()
            assert page.locator('select[aria-label="Operation"] option[value="derive_duration"]').count() == 0
            assert 'continuous (suggested)' in page.locator('.matrix-column-inspector').inner_text()
            page.get_by_label('Group proposed layout').select_option('statistical_type')
            page.get_by_label(f'Select identifier ({identity})',exact=True).uncheck()
            page.get_by_label('Column to move').select_option(state)
            page.get_by_role('button',name='Move column earlier').click()
            page.get_by_role('button',name='Use proposed column layout').click()
            grid = page.get_by_role('table',name='Working matrix values')
            assert grid.locator('thead th').all_text_contents() == ['Row','state','measurement']
            grid.locator('tbody td').nth(1).dblclick()
            page.get_by_label('Edit working cell').fill('invalid measurement')
            page.get_by_label('Edit working cell').press('Enter')
            page.wait_for_function("document.querySelectorAll('.matrix-grid tbody td')[1].innerText==='invalid measurement'")
            assert 'unspecified' in page.locator('.matrix-column-inspector').inner_text()
            page.get_by_role('button',name='Next page').click()
            page.wait_for_function("document.querySelector('.matrix-pagination').innerText.includes('Page 2 of 3')")
            page.get_by_role('button',name='Finalize extraction').click()
            page.get_by_role('button',name='Download CSV',exact=True).wait_for()
            assert len(final) == 1
            decoded = decode_working_matrix_export(final[0])
            assert [c['id'] for c in decoded['columns']] == [state,measure]
            assert decoded['rows'][0]['values'][measure] == 'invalid measurement'
            assert len(decoded['rows']) == 101 and path.read_bytes() == original
            path.write_text('measurement,state,identifier\n2,Idle,001\n')
            page.get_by_role('button',name='Finalize extraction').click()
            page.wait_for_function("document.querySelector('#matrix-working > [role=status]').innerText.includes('revision changed')")
            assert page.get_by_role('button',name='Download CSV',exact=True).count() == 0
        finally:
            browser.close()
