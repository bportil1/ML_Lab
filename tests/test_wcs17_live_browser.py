"""Opt-in real HTTP/browser journey. No mocks and no remote network access."""
import json
import os
import shutil
import threading

import pytest

from test_wcs10_recursive_xml_publication import fixture, ROOT, EVENT
from test_wcs17_integrated_acceptance import snapshot


@pytest.mark.skipif(os.environ.get('WCS17_BROWSER') != '1',
                    reason='opt-in live acceptance: WCS17_BROWSER=1')
@pytest.mark.parametrize('mount', ['', '/host/ml'])
def test_real_browser_dataset_profile_hierarchy_and_linked_reports(tmp_path,mount):
    flask=pytest.importorskip('flask')
    api=pytest.importorskip('playwright.sync_api')
    from werkzeug.serving import make_server
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.ui.workbench_structured_routes import _shared_graph_available
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from importlib.resources import files
    if not _shared_graph_available() or not files('pah_shared').joinpath('static','readonly_matrix.css').is_file():
        pytest.fail('Install updated local PAH_Shared graph and matrix assets before live acceptance')
    exe=os.environ.get('WCS17_CHROMIUM') or shutil.which('chromium') or shutil.which('google-chrome')
    if not exe:
        pytest.fail('Set WCS17_CHROMIUM to a locally installed Chromium executable')
    recipe,_=fixture(tmp_path,explode=True)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    original=snapshot(tmp_path)
    app=flask.Flask(__name__)
    app.config.update(TESTING=True,SECRET_KEY='wcs17-local-acceptance')
    app.register_blueprint(create_ui_blueprint(name='wcs17_live',experiment_project_root=str(tmp_path)),url_prefix=mount or '/')
    server=make_server('127.0.0.1',0,app,threaded=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        with api.sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=exe,args=['--no-sandbox','--disable-dev-shm-usage'])
            try:
                context=browser.new_context(accept_downloads=True)
                blocked=[];errors=[]
                def local_only(route):
                    if route.request.url.startswith(base+'/'): route.continue_()
                    else:
                        blocked.append(route.request.url.split('?',1)[0]);route.abort()
                context.route('**/*',local_only)
                page=context.new_page();page.set_default_timeout(20000)
                page.on('pageerror',lambda error: errors.append(str(error)))
                page.goto(base+mount+'/workbench/dataset/select-file?path='+relative)
                page.get_by_role('button',name='Select all predictors',exact=True).click()
                assert page.locator('input[data-predictor-metadata]:checked').count()==0
                page.get_by_role('button',name='Activate selected dataset').click()
                page.get_by_role('heading',name='Active dataset updated').wait_for()
                page.get_by_role('link',name='Continue to Feature Profiling').click()
                page.get_by_role('link',name='Inspect active dataset').click()
                page.locator('[data-feature-workbench]').wait_for()
                page.locator('[data-feature-select="name"]').click()
                page.locator('[data-feature-workbench][data-selected="name"]').wait_for()
                page.locator('[data-feature-detail="feature"]').wait_for()
                with page.expect_download() as download:
                    page.locator('[data-feature-export]').click()
                profile=json.loads(open(download.value.path(),encoding='utf8').read())
                assert profile['summary']['profiled_row_count']==4
                assert profile['matrix']['omitted_count']==0
                page.goto(base+mount+'/workbench/structured?use_active=1')
                page.locator('[data-graph-action="open"]').click()
                page.locator('[data-graph-rows] button').first.wait_for()
                assert 'Analysis population: main' in page.locator('[data-graph-population-status]').inner_text()
                page.locator('[data-cross-ancestor]').select_option('main')
                page.locator('[data-cross-descendant]').select_option('events')
                page.locator('[data-cross-mode]').select_option('occurrence')
                page.locator('[data-cross-compute]').click()
                page.locator('[data-cross-results]:not([hidden])').wait_for()
                with page.expect_download() as download:
                    page.locator('[data-cross-export]').click()
                linked=json.loads(open(download.value.path(),encoding='utf8').read())['report']
                assert linked['count_distribution']['support']==3
                assert linked['support']['verified_zero_descendant_ancestors']==1
                page.locator('[data-graph-row-search]').fill(EVENT+'/status')
                page.locator('[data-graph-rows] button').filter(has_text='node ·').first.click()
                page.locator('[data-graph-population-actions]').get_by_role('button',name='Analyze events',exact=True).click()
                page.locator('[data-graph-action="open"]').click()
                page.locator('[data-graph-rows] button').first.wait_for()
                assert 'Analysis population: events' in page.locator('[data-graph-population-status]').inner_text()
                page.locator('[data-graph-row-search]').fill(EVENT+'/status')
                page.locator('[data-graph-rows] button').filter(has_text='node ·').first.click()
                page.locator('[data-hia-context-scope="atomic"]').click()
                page.locator('[data-hia-context-results]:not([hidden])').wait_for()
                with page.expect_download() as download:
                    page.locator('[data-hia-context-export]').click()
                report=json.loads(open(download.value.path(),encoding='utf8').read())
                assert report['context']['population_id']=='events'
                assert report['report']['status_counts']=={'present':1,'empty':1,'missing':1,'explicit_null':1}
                assert all(p.read_bytes()==content for p,content in original.items())
                assert not blocked,repr(blocked)
                assert not errors,repr(errors)
            finally:
                browser.close()
    finally:
        server.shutdown();thread.join(timeout=5)
