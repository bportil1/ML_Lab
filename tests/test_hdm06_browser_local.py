"""HDM-06: offline browser real extraction and detached recursive reopening.

No live Flask/PAH server, external URL, or actual networking is involved.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import base64

import pytest


def test_browser_extracts_eop2_and_reopens_independently(tmp_path):
    playwright = pytest.importorskip('playwright.sync_api')
    executable = shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Local Chromium not installed; no download attempted')
    from importlib.resources import files
    from ml_lab.data.matrix_owner import preview_owned_matrix
    from ml_lab.data.hierarchical_view import browse_owned_structured_cell
    fixture = Path(__file__).parent / 'fixtures' / 'hdm00' / 'nested_cells.csv'
    path = tmp_path / 'events.csv'
    path.write_bytes(fixture.read_bytes())
    original = path.read_bytes()
    shared = files('pah_shared').joinpath('static')
    ui_script = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static/ml_lab_matrix_working.js'
    html = '''<!doctype html><html><body>
    <section id="matrix-working" data-workbench-url="/matrix/workbench"
      data-finalize-url="/matrix/finalize" data-shared-workbench-url="/pah-shared/matrix_workbench.mjs"
      data-shared-viewer-url="/pah-shared/hierarchical_matrix_viewer.mjs"
      data-hierarchy-url="/matrix/hierarchy"></section>
    <section id="hierarchical-matrix-browser"></section></body></html>'''
    calls = []

    def dispatch(url, body):
        calls.append((url, body))
        try:
            if url == '/matrix/workbench':
                result = preview_owned_matrix(path, body, header_mode='present')
            elif url == '/matrix/hierarchy':
                result = browse_owned_structured_cell(path, body, header_mode='present')
            else:
                raise AssertionError(f'Unexpected URL: {url}')
            return {'ok': True, 'status': 200, 'payload': result}
        except ValueError as exc:
            return {'ok': False, 'status': 400, 'payload': {'error': str(exc)}}

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=['--no-sandbox','--disable-background-networking'])
        try:
            context = browser.new_context()
            context.route('**/*',lambda route:route.abort())  # no external requests
            page = context.new_page()
            page.set_content(html)
            page.expose_function('offlineDispatch', dispatch)
            combined = '\n'.join([
                shared.joinpath('matrix_inspector.mjs').read_text(),
                shared.joinpath('matrix_editor.mjs').read_text(),
                '\n'.join(line for line in shared.joinpath('matrix_workbench.mjs').read_text().splitlines()
                          if not line.startswith('import ')),
            ])
            workbench_module = 'data:text/javascript;base64,' + base64.b64encode(combined.encode()).decode()
            viewer_module = 'data:text/javascript;base64,' + base64.b64encode(
                shared.joinpath('hierarchical_matrix_viewer.mjs').read_bytes()).decode()
            page.evaluate('''({workbench,viewer})=>{
                const root=document.getElementById('matrix-working');
                root.dataset.sharedWorkbenchUrl=workbench;
                root.dataset.sharedViewerUrl=viewer;
                window.fetch=async(url,options={})=>{
                    const r=await offlineDispatch(url,options.body?JSON.parse(options.body):null);
                    return {ok:r.ok,status:r.status,json:async()=>r.payload};
                };
            }''',{'workbench':workbench_module,'viewer':viewer_module})
            page.add_script_tag(content=ui_script.read_text())
            grid = page.get_by_role('table', name='Working matrix values')
            grid.locator('tbody tr').first.wait_for()
            original_text = grid.locator('tbody tr').first.locator('td').nth(1).inner_text()
            grid.locator('tbody tr').first.locator('td').nth(1).click()
            page.get_by_role('button', name='Inspect structured cell').click()
            browser_section = page.locator('#hierarchical-matrix-browser')
            browser_section.get_by_role('button', name='[2]').wait_for()
            assert 'source revision pinned' in browser_section.inner_text()
            browser_section.get_by_role('button',name='Table').click()
            assert 'eop0' in browser_section.inner_text() and 'eop3' in browser_section.inner_text()
            browser_section.get_by_role('button',name='Hierarchy').click()
            browser_section.get_by_role('button', name='[2]').click()
            browser_section.get_by_role('button', name='Select current subtree').click()
            browser_section.get_by_role('button', name='Preview selected').click()
            browser_section.get_by_text('Included 8 / 33 nodes; excluded 25.').wait_for()
            assert 'Records (object entries in arrays): 1 / 4.' in browser_section.inner_text()
            assert 'no extraction' in browser_section.inner_text().lower()
            browser_section.get_by_role('button', name='Extract selected subtrees').click()
            derived = page.locator('.hdm-detached-artifact')
            derived.get_by_role('heading', name='Detached subtree artifact (not saved)').wait_for()
            derived.get_by_role('button', name='attribute6').wait_for()
            derived.get_by_role('button', name='attribute6').click()
            derived.get_by_role('button', name='[0]').wait_for()
            derived.get_by_role('button', name='[0]').click()
            assert 'TEST Failed.' in derived.inner_text()
            derived.get_by_role('button', name='Raw').click()
            assert 'Normalized JSON' in derived.inner_text()
            assert 'not saved' in derived.inner_text().lower()
            browser_section.get_by_role('button', name='attribute6').wait_for()
            browser_section.get_by_role('button', name='attribute6').click()
            browser_section.get_by_role('button', name='[0]').wait_for()
            browser_section.get_by_role('button', name='[0]').click()
            assert 'TEST Failed.' in browser_section.inner_text()
            browser_section.get_by_role('button',name='Raw').click()
            assert 'Normalized JSON' in browser_section.inner_text()
            assert grid.locator('tbody tr').first.locator('td').nth(1).inner_text() == original_text
            assert path.read_bytes() == original
        finally:
            browser.close()
    assert any(url == '/matrix/hierarchy' and body['mode']=='table' for url,body in calls)
    assert any(url == '/matrix/hierarchy' and body['mode']=='selection_preview' for url,body in calls)
    assert any(url == '/matrix/hierarchy' and body['mode']=='extract' for url,body in calls)
    assert any(url == '/matrix/hierarchy' and body['mode']=='detached' for url,body in calls)
    assert not any(url == '/matrix/finalize' for url,_ in calls)
