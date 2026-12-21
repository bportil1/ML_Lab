"""HDM-11 offline Chromium: shared viewer wires the explicit stream callback."""
import base64
import json
from pathlib import Path
import shutil
import pytest


def test_linked_stream_selection_browser(tmp_path):
    pwapi = pytest.importorskip('playwright.sync_api')
    executable = shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Local Chromium unavailable; never download browsers')
    from test_hdm10_xml_linked_datamatrix import build
    from ml_lab.data.xml_linked_datamatrix import browse_xml_linked_datamatrix
    from importlib.resources import files
    manifest, originals, _ = build(tmp_path, explode=True)
    before = {p.name:p.read_bytes() for p in (tmp_path/'analysis').iterdir()}
    shared = files('pah_shared').joinpath('static/linked_datamatrix_viewer.mjs').read_text()
    data_uri = 'data:text/javascript;base64,' + base64.b64encode(shared.encode()).decode()
    def dispatch(body):
        return browse_xml_linked_datamatrix(manifest, body)
    with pwapi.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=['--no-sandbox','--disable-background-networking'])
        try:
            context = browser.new_context(accept_downloads=True)
            context.route('**/*', lambda route: route.abort())
            page = context.new_page()
            page.set_content('<section id="hdm-linked-collection"></section>')
            page.expose_function('offlineDispatch', dispatch)
            page.evaluate('''viewer => {
                window.streamSelection = null;
                import(viewer).then(async shared => {
                    const root = document.getElementById('hdm-linked-collection');
                    window.linkedViewer=shared.mountLinkedDataMatrixViewer(root,{
                        request:body=>offlineDispatch(body),
                        streamDownload:selection=>{ window.streamSelection = selection; }
                    });
                    await window.linkedViewer.open();
                });
            }''', data_uri)
            root = page.locator('#hdm-linked-collection')
            root.get_by_role('button',name='system · 2 output row(s), 2 children').first.wait_for()
            root.get_by_role('button',name='system · 2 output row(s), 2 children').first.click()
            root.get_by_role('button',name='Download complete subtree (streamed)').click()
            page.wait_for_function('window.streamSelection !== null')
            selected = page.evaluate('window.streamSelection')
            assert selected['node_id'].startswith('linked-node:')
            assert selected['source']['revision'] == browse_xml_linked_datamatrix(manifest,{'mode':'overview'})['source']['revision']
        finally:
            browser.close()
    assert {p.name:p.read_bytes() for p in (tmp_path/'analysis').iterdir()} == before
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()} == originals
