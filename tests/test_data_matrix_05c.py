"""Complete owner-backed column inspection, with lossless source evidence."""
import csv
import hashlib

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import profile_owned_matrix, resolve_matrix_source, MatrixSourceChanged
from ml_lab.data.matrix_profile import _suggest


@pytest.mark.parametrize('values,kind', [
    (['12', '2', '-1'], 'discrete'),
    (['12345678901234567890.123456789', '0.00000000000000000001'], 'continuous'),
    (['1e+50', '2e+51'], 'discrete'),
    (['0001', '0002'], 'identifier'),
    (['Active', 'Idle'], 'nominal'),
    (['true', 'false'], 'binary'),
    (['0', '1'], 'discrete'),
    (['12:00', '23:59:59'], 'time_of_day'),
    (['2024-02-29', '2024-03-01'], 'date'),
    (['2024-02-29T12:00:00Z', '2024-03-01T12:00:00+02:00'], 'timestamp'),
    (['12:00', '2024-02-29'], 'unspecified'),
    (['12:00', '24:00'], 'unspecified'),
    (['2', 'NA'], 'unspecified'),
    (['', ''], 'unspecified'),
    ([f'description {i}' for i in range(150)], 'free_text'),
])
def test_type_suggestions(values, kind):
    assert _suggest('feature', values)['statistical_type'] == kind


def test_exact_counts_and_raw_values(tmp_path):
    path = tmp_path / 'input.csv'
    rows = [['001', '1.25', 'active', '08:00', 'constant', r'\N'],
            ['002', '2.50', 'idle', '08:01', 'constant', 'NA'],
            ['003', '', 'active', '08:02', 'constant', '']]
    with path.open('w', newline='') as f:
        csv.writer(f).writerows([['identifier','measurement','state','start','fixed','literal'], *rows])
    before = path.read_bytes()
    p = profile_owned_matrix(path)
    s = resolve_matrix_source(path)
    assert p['source'] == s['source']
    assert 'rows' not in p
    assert [c['column_id'] for c in p['columns']] == [c['id'] for c in s['columns']]
    cols = {c['title']: c for c in p['columns']}
    assert cols['measurement']['inferred_statistical_type'] == 'continuous'
    assert cols['measurement']['storage_kind'] == 'text'
    assert cols['measurement']['statistical_type'] == 'unspecified'
    assert cols['measurement']['missing_count'] == 0
    assert cols['measurement']['unique_count'] == 3
    assert '1 empty text' in cols['measurement']['inference_reason']
    assert cols['literal']['unique_count'] == 3 and cols['literal']['missing_count'] == 0
    assert cols['fixed']['constant'] is True
    assert cols['state']['cardinality_ratio'] == 2/3
    assert [[r['values'][c['id']] for c in s['columns']] for r in s['rows']] == rows
    assert path.read_bytes() == before


def test_late_mixed_value_is_not_hidden_by_preview(tmp_path):
    path = tmp_path / 'full.csv'
    path.write_text('measurement,group\n' + ''.join(f'{i}.5,a\n' for i in range(10037)) + 'not numeric,b\n')
    p = profile_owned_matrix(path)
    assert p['coverage']['row_count'] == 10038
    assert p['columns'][0]['unique_count'] == 10038
    assert p['columns'][0]['inferred_statistical_type'] == 'unspecified'
    assert p['columns'][1]['near_constant'] is True


def test_stale_source_page_rejected(tmp_path):
    path = tmp_path / 'input.csv'; path.write_text('x,y\n1,2\n3,4\n')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert profile_owned_matrix(path, expected_file_sha256=sha)['source']['file_sha256'] == sha
    path.write_text('x,y\n5,2\n3,4\n')
    with pytest.raises(MatrixSourceChanged):
        profile_owned_matrix(path, expected_file_sha256=sha)


def test_verified_xml_nulls_are_not_empty_text(tmp_path):
    from test_ml_uw_21_null_aware_export import _recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    path = tmp_path / 'collection.csv'
    materialize_xml_collection(_recipe(tmp_path), path, confirm=True)
    p = profile_owned_matrix(path)
    s = resolve_matrix_source(path)
    assert any(c['null_count'] for c in p['columns'])
    for c in p['columns']:
        values = [r['values'][c['column_id']] for r in s['rows']]
        assert c['null_count'] == sum(v is None for v in values)
        assert c['unique_count'] == len({v for v in values if v is not None})


def test_signed_profile_route_and_asset(tmp_path):
    pytest.importorskip('flask')
    import re
    from flask import Flask
    from ml_lab.ui import create_ui_blueprint
    path = tmp_path / 'input.csv'; path.write_text('x,y\n1,2\n3,4\n')
    app = Flask(__name__); app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='matrix_test', experiment_project_root=tmp_path), url_prefix='/module')
    client = app.test_client()
    html = client.post('/module/data', data={'paths': str(path)}).get_data(as_text=True)
    source = re.search(r'href="([^"]+/data/source/[^"/]+)"', html).group(1).replace('&amp;', '&')
    matrix = client.get(source + '/matrix?legacy=1')
    assert b'matrix-profile-panel' in matrix.data
    assert b'ml_lab_matrix_profile.js' in matrix.data
    url = source + '/matrix/profile?sha256=' + hashlib.sha256(path.read_bytes()).hexdigest()
    response = client.get(url)
    assert response.status_code == 200 and response.headers['Cache-Control'] == 'no-store'
    assert response.get_json()['coverage']['row_count'] == 2
    assert client.get('/module/pah-shared/matrix_inspector.mjs').status_code == 200
    assert client.get('/module/data/source/forged/matrix/profile').status_code == 404
    path.write_text('x,y\n9,2\n3,4\n')
    assert client.get(url).status_code == 409


def test_inspector_mounts_real_owner_profile_in_local_browser(tmp_path):
    import base64
    from importlib.resources import files
    from pathlib import Path
    import shutil
    playwright = pytest.importorskip('playwright.sync_api')
    executable = shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Installed Chromium required; no download attempted')
    path = tmp_path / 'input.csv'
    path.write_text('measurement,state,other\n1.25,active,2.5\n2.5,idle,3.25\n')
    profile = profile_owned_matrix(path)
    module = files('pah_shared').joinpath('static', 'matrix_inspector.mjs').read_bytes()
    module_url = 'data:text/javascript;base64,' + base64.b64encode(module).decode('ascii')
    script = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static/ml_lab_matrix_profile.js'
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=['--no-sandbox', '--disable-background-networking'])
        try:
            context = browser.new_context()
            context.route('**/*', lambda route: route.abort())
            page = context.new_page()
            page.set_content('''<details id="matrix-profile-panel" data-profile-url="/fixture">
              <summary>Inspect and group columns</summary><button id="matrix-profile-refresh">Refresh</button>
              <p id="matrix-profile-status"></p><div id="matrix-profile-inspector"></div></details>''')
            page.evaluate('''({moduleUrl, profile}) => {
              document.querySelector('#matrix-profile-panel').dataset.inspectorUrl = moduleUrl;
              window.requests = 0;
              window.fetch = async () => { window.requests++; return {ok:true,json:async()=>profile}; };
            }''', {'moduleUrl': module_url, 'profile': profile})
            page.add_script_tag(content=script.read_text())
            assert page.evaluate('requests') == 0
            page.get_by_text('Inspect and group columns', exact=True).click()
            inspector = page.locator('#matrix-profile-inspector')
            inspector.get_by_role('heading', name='Column inspector').wait_for()
            assert 'continuous (suggested)' in inspector.inner_text()
            inspector.get_by_label('Group proposed layout').select_option('statistical_type')
            assert inspector.locator('[aria-label="Proposed extraction order"] li').all_text_contents() == ['measurement', 'other', 'state']
            assert inspector.get_by_role('button', name='Use proposed column layout').is_disabled()
            inspector.get_by_role('button', name='measurement', exact=True).click()
            assert 'All nonempty values are finite numeric text' in inspector.locator('.matrix-inspector-details').inner_text()
            assert page.evaluate('requests') == 1
            page.get_by_role('button', name='Refresh', exact=True).click()
            inspector.get_by_role('heading', name='Column inspector').wait_for()
            assert inspector.locator('[aria-label="Proposed extraction order"] li').all_text_contents() == ['measurement', 'state', 'other']
            assert page.evaluate('requests') == 2
        finally:
            browser.close()
