"""End-to-end universal matrix acceptance, including portable browser downloads."""
import base64
import csv
import json
import shutil
from pathlib import Path
from importlib.resources import files

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, finalize_owned_matrix, register_owned_matrix,
                         resolve_matrix_source, resolve_selected_matrix, profile_file)
from ml_lab.data.matrix_registration import matrix_manifest_path, read_registered_matrix
from ml_lab.experiments import (ExperimentStore, create_workbench_instance, get_workbench_instance,
                                select_workbench_dataset, select_experiment_dataset,
                                configure_experiment_model, run_configured_experiment, verify_selection)
from ml_lab.experiments.datasets import automatic_predictor_metadata, DatasetSelectionError
from ml_lab.ui.structured_workbench import read_source
from ml_lab.structured import estimate_information


@pytest.mark.parametrize('fmt', ['csv', 'tsv'])
def test_download_exchange_matches_publication_and_preserves_xml_metadata(tmp_path, fmt):
    from test_ml_uw_21_null_aware_export import _recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    source = tmp_path / 'collection.csv'
    materialize_xml_collection(_recipe(tmp_path), source, confirm=True)
    p = preview_owned_matrix(source)
    names = {c['title']: c['id'] for c in p['columns']}
    ops = [dict(op='rename_column', column_id=names['__source_file'], title='Origin')]
    w = preview_owned_matrix(source, dict(source=p['source'], operations=ops, page=0, page_size=50))
    q = dict(source=p['source'], working_source=w['working_source'], operations=w['operations'],
             column_ids=[c['id'] for c in reversed(w['columns'])], row_ids=None, format=fmt)
    exported = finalize_owned_matrix(source, q)
    saved = Path(register_owned_matrix(source, q, project_root=tmp_path)['path'])
    download = tmp_path / ('download.' + fmt)
    download.write_bytes(exported['text'].encode('utf-8'))
    matrix_manifest_path(download).write_text(json.dumps(exported['manifest']), encoding='utf-8')
    assert read_registered_matrix(download)[0:2] == read_registered_matrix(saved)[0:2]
    assert names['__source_file'] in exported['manifest']['predictor_metadata_ids']
    assert 'Origin' in automatic_predictor_metadata(download)
    assert 'Comments' in automatic_predictor_metadata(download)
    store = ExperimentStore(tmp_path)
    for path in (download, saved):
        exp = select_experiment_dataset(store, path)
        assert 'Origin' not in exp['dataset_ref']['feature_columns']
        assert 'Comments' not in exp['dataset_ref']['feature_columns']
        assert resolve_selected_matrix(store, exp['dataset_ref'])['rows'] == p['rows']


def test_browser_download_save_reopen_and_scientific_execution(tmp_path):
    playwright = pytest.importorskip('playwright.sync_api')
    executable = shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Installed Chromium required; no download attempted')
    source = tmp_path / 'source.csv'
    with source.open('w', newline='') as f:
        csv.writer(f).writerows([['measurement', 'start_time', 'end_time', 'state'],
            *[[f'{i}.25', '08:00:00', f'08:{i:02d}:00', (r'\N', 'NA', '')[i % 3]] for i in range(53)]])
    before = source.read_bytes()
    p = preview_owned_matrix(source)
    measurement, start, end, state = [c['id'] for c in p['columns']]
    store = ExperimentStore(tmp_path)
    instance = create_workbench_instance(store)
    saved = []
    static = files('pah_shared').joinpath('static')
    code = '\n'.join([static.joinpath('matrix_inspector.mjs').read_text(),
        static.joinpath('matrix_editor.mjs').read_text(), '\n'.join(line for line in
        static.joinpath('matrix_workbench.mjs').read_text().splitlines() if not line.startswith('import '))])
    module_url = 'data:text/javascript;base64,' + base64.b64encode(code.encode()).decode()
    script = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static/ml_lab_matrix_working.js'

    def dispatch(url, body):
        try:
            if url == '/register':
                result = register_owned_matrix(source, body, project_root=tmp_path)
                selected = select_workbench_dataset(store, instance['instance_id'], result['path'],
                                                     expected_generation=instance['generation'])
                saved.append((result, selected))
                result = {**result, 'workbench_activated': True, 'source_url': '/saved'}
            elif url == '/final':
                result = finalize_owned_matrix(source, body)
            else:
                result = preview_owned_matrix(source, body)
            return {'ok': True, 'status': 200, 'payload': result}
        except (OSError, ValueError) as exc:
            return {'ok': False, 'status': 400, 'payload': {'error': str(exc)}}

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=['--no-sandbox', '--disable-background-networking'])
        try:
            context = browser.new_context(accept_downloads=True)
            context.route('**/*', lambda route: route.abort())
            page = context.new_page()
            page.expose_function('dispatch', dispatch)
            page.set_content('<section id="matrix-working" data-workbench-url="/preview" data-finalize-url="/final" data-register-url="/register"></section>')
            page.evaluate('''url=>{document.querySelector('#matrix-working').dataset.sharedWorkbenchUrl=url;
                window.fetch=async(url,options)=>{const r=await dispatch(url,options.body?JSON.parse(options.body):null);return {ok:r.ok,status:r.status,json:async()=>r.payload}};}''', module_url)
            page.add_script_tag(content=script.read_text())
            grid = page.get_by_role('table', name='Working matrix values')
            grid.locator('td').first.wait_for()
            page.get_by_label('Operation', exact=True).select_option('derive_duration')
            page.get_by_label('Temporal format').select_option('time_of_day')
            page.get_by_label('Start column', exact=True).select_option(start)
            page.get_by_label('End column', exact=True).select_option(end)
            page.get_by_label('Duration units').select_option('seconds')
            page.get_by_label('New column title').fill('Duration')
            page.get_by_role('button', name='Preview operation').click()
            grid.get_by_role('columnheader', name='Duration').wait_for()
            page.get_by_label(f'Select start_time ({start})', exact=True).uncheck()
            page.get_by_label(f'Select end_time ({end})', exact=True).uncheck()
            page.get_by_label('Column to move').select_option('duration:1')
            page.get_by_role('button', name='Move column earlier').click()
            page.get_by_role('button', name='Move column earlier').click()
            page.get_by_role('button', name='Use proposed column layout').click()
            page.get_by_role('button', name='Next page').click()
            page.wait_for_function("document.querySelector('.matrix-pagination').innerText.includes('Page 2 of 2')")
            last = grid.locator('tbody tr').last
            last.locator('td').nth(1).dblclick()
            page.get_by_label('Edit working cell').fill('99.25')
            page.get_by_label('Edit working cell').press('Enter')
            page.wait_for_function("document.querySelector('.matrix-grid tbody tr:last-child td:nth-of-type(2)').innerText==='99.25'")
            last.locator('td').last.click()
            page.get_by_role('button', name='Set selected cells to null').click()
            page.wait_for_function("document.querySelector('.matrix-grid tbody tr:last-child td:last-child').title==='Explicit null'")
            page.get_by_label('Export format', exact=True).select_option('tsv')
            page.get_by_role('button', name='Finalize extraction').click()
            with page.expect_download() as item:
                page.get_by_role('button', name='Download TSV', exact=True).click()
            table = item.value
            assert table.suggested_filename == 'matrix.tsv'
            downloaded = tmp_path / table.suggested_filename
            table.save_as(downloaded)
            with page.expect_download() as item:
                page.get_by_role('button', name='Download matrix manifest JSON', exact=True).click()
            companion = item.value
            assert companion.suggested_filename == 'matrix.tsv.matrix.json'
            companion.save_as(tmp_path / companion.suggested_filename)
            page.get_by_role('button', name='Save as project dataset').click()
            page.get_by_role('link', name='Open saved dataset').wait_for()
            assert 'saved dataset is active' in page.get_by_role('status').first.inner_text()
        finally:
            browser.close()
    result, activated = saved[0]
    published = Path(result['path'])
    assert result['columns'] == ['Duration', 'measurement', 'state'] and result['rows'] == 53
    assert downloaded.read_bytes() == published.read_bytes()
    assert read_registered_matrix(downloaded)[0:2] == read_registered_matrix(published)[0:2]
    current = get_workbench_instance(ExperimentStore(tmp_path), instance['instance_id'])
    assert current['generation'] == activated['generation'] and current['status'] == 'ready'
    selection = current['active_dataset']
    snapshot = resolve_selected_matrix(store, selection)
    assert [r['id'] for r in snapshot['rows']] == [r['id'] for r in resolve_matrix_source(source)['rows']]
    assert snapshot['rows'][-1]['values'] == {'duration:1': 3120, measurement: '99.25', state: None}
    assert snapshot['rows'][0]['values'][state] == r'\N'
    assert snapshot['rows'][1]['values'][state] == 'NA'
    assert snapshot['rows'][2]['values'][state] == ''
    assert profile_file(published).profiled_row_count == 53
    obj, _ = read_source(tmp_path, downloaded.name + '.matrix.json', 'auto')
    entropy = estimate_information(obj, measure='entropy', x='state')
    assert entropy['status'] == 'ok' and entropy['support']['included_rows'] == 52
    exp = select_experiment_dataset(store, published, feature_columns=['Duration', 'measurement'])
    config = configure_experiment_model(store, exp['experiment_id'], family='representation', method='pca',
        settings={'config': {'n_components': 1}}, expected_revision=exp['revision'])
    run = run_configured_experiment(store, config['experiment_id'], seed=19)
    assert run['status'] == 'succeeded'
    assert any(a['path'].endswith('.matrix.json') and a['sha256'] == selection['matrix_manifest']['sha256']
               for a in run['artifacts'])
    assert source.read_bytes() == before
    manifest = matrix_manifest_path(published)
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    with pytest.raises(DatasetSelectionError):
        verify_selection(store, selection)
