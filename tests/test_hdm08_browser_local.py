"""HDM-07 offline browser exercising real shared JS, never making network calls."""
from __future__ import annotations

from pathlib import Path
import base64
import shutil
import pytest


def test_hdm08_projection_and_nested_inspection(tmp_path):
    playwright=pytest.importorskip('playwright.sync_api')
    executable=shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:pytest.skip('Local Chromium unavailable; no download attempted')
    from importlib.resources import files
    from ml_lab.data.matrix_owner import preview_owned_matrix
    from ml_lab.data.hierarchical_view import browse_owned_structured_cell
    fixture=Path(__file__).parent/'fixtures'/'hdm00'/'nested_cells.csv'
    path=tmp_path/'events.csv';path.write_bytes(fixture.read_bytes());original=path.read_bytes()
    shared=files('pah_shared').joinpath('static')
    ui_script=Path(__file__).resolve().parents[1]/'src/ml_lab/ui/static/ml_lab_matrix_working.js'
    html='''<!doctype html><html><body><section id="matrix-working"
    data-workbench-url="/matrix/workbench" data-finalize-url="/matrix/finalize"
    data-shared-workbench-url="/pah-shared/matrix_workbench.mjs"
    data-shared-viewer-url="/pah-shared/hierarchical_matrix_viewer.mjs"
    data-shared-child-viewer-url="/pah-shared/hierarchical_child_matrix_viewer.mjs"
    data-shared-projection-viewer-url="/pah-shared/hierarchical_projection_viewer.mjs"
    data-hierarchy-url="/matrix/hierarchy"></section>
    <section id="hierarchical-matrix-browser"></section></body></html>'''
    calls=[]
    def dispatch(url,body):
        calls.append((url,body))
        try:
            if url=='/matrix/workbench':result=preview_owned_matrix(path,body,header_mode='present')
            elif url=='/matrix/hierarchy':result=browse_owned_structured_cell(path,body,header_mode='present')
            else:raise AssertionError(f'Unexpected URL: {url}')
            return {'ok':True,'status':200,'payload':result}
        except ValueError as exc:
            return {'ok':False,'status':400,'payload':{'error':str(exc)}}
    def data_js(text):return 'data:text/javascript;base64,'+base64.b64encode(text.encode()).decode()
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,
                                   args=['--no-sandbox','--disable-background-networking'])
        try:
            context=browser.new_context();context.route('**/*',lambda route:route.abort())
            page=context.new_page();page.set_content(html);page.expose_function('offlineDispatch',dispatch)
            workbench='\n'.join([shared.joinpath('matrix_inspector.mjs').read_text(),
                   shared.joinpath('matrix_editor.mjs').read_text(),
                   '\n'.join(line for line in shared.joinpath('matrix_workbench.mjs').read_text().splitlines()
                       if not line.startswith('import '))])
            page.evaluate('''({workbench,viewer,child,projection})=>{
              const root=document.getElementById('matrix-working');
              root.dataset.sharedWorkbenchUrl=workbench;
              root.dataset.sharedViewerUrl=viewer;
              root.dataset.sharedChildViewerUrl=child;
              root.dataset.sharedProjectionViewerUrl=projection;
              window.fetch=async(url,options={})=>{
                const r=await offlineDispatch(url,options.body?JSON.parse(options.body):null);
                return {ok:r.ok,status:r.status,json:async()=>r.payload};
              };
            }''',{'workbench':data_js(workbench),
                  'viewer':data_js(shared.joinpath('hierarchical_matrix_viewer.mjs').read_text()),
                  'child':data_js(shared.joinpath('hierarchical_child_matrix_viewer.mjs').read_text()),
                  'projection':data_js(shared.joinpath('hierarchical_projection_viewer.mjs').read_text())})
            page.add_script_tag(content=ui_script.read_text())
            grid=page.get_by_role('table',name='Working matrix values')
            grid.locator('tbody tr').first.wait_for()
            value=grid.locator('tbody tr').first.locator('td').nth(1)
            original_text=value.inner_text();value.click()
            page.get_by_role('button',name='Inspect structured cell').click()
            source=page.locator('#hierarchical-matrix-browser')
            source.get_by_role('button',name='Select current subtree').click()
            source.get_by_role('button',name='Extract selected subtrees').click()
            derived=page.locator('.hdm-detached-artifact')
            child=derived.locator('[aria-label="Child DataMatrix"]')
            child.get_by_text('4 records · 6 attributes').wait_for()
            assert 'paged preview' in child.inner_text()
            child.get_by_role('button',name='Materialize complete child DataMatrix').click()
            child.get_by_text('materialized in memory').wait_for()
            assert 'eop0' in child.inner_text() and 'eop3' in child.inner_text()
            child.get_by_role('button',name='Inspect 2 / attribute6').click()
            nested=derived.locator('[aria-label="Nested child cell browser"]')
            nested.get_by_role('button',name='[0]').wait_for()
            nested.get_by_role('button',name='[0]').click()
            assert 'TEST Failed.' in nested.inner_text()
            projection=derived.locator('[aria-label="Subtree projection"]')
            projection.get_by_text('Selected columns (output order)').wait_for()
            # Retain only attribute3 and attribute6, in that explicit order.
            # These are real browser checkbox interactions, not a mocked plan.
            for column in ('attribute1','attribute2','attribute4','attribute5'):
                projection.get_by_label(column,exact=True).uncheck()
            assert projection.get_by_text('Output order: attribute3 → attribute6').count()==1
            projection.get_by_role('button',name='Move attribute6 earlier').click()
            assert projection.get_by_text('Output order: attribute6 → attribute3').count()==1
            projection.get_by_role('button',name='Move attribute6 later').click()
            projection.get_by_label('Include only checked records (across pages)').check()
            projection.locator('[data-role="record-list"] input[type="checkbox"]').nth(2).check()
            projection.locator('[data-role="record-list"] input[type="checkbox"]').nth(0).check()
            projection.get_by_role('button',name='Preview selected projection').click()
            projection.get_by_text('2 displayed / 2 selected records').wait_for()
            assert 'eop2' in projection.inner_text() and 'eop0' in projection.inner_text()
            projection.get_by_label('Include only checked records (across pages)').uncheck()
            projection.get_by_role('button',name='Preview selected projection').click()
            projection.get_by_text('4 displayed / 4 selected records').wait_for()
            assert [e.inner_text() for e in projection.locator('thead th').all()]==['Record','attribute3','attribute6']
            projection.get_by_role('button',name='Materialize complete projected DataMatrix').click()
            projection.get_by_text('complete in memory').wait_for()
            projection.get_by_role('button',name='Inspect 0 / attribute6').click()
            projbrowse=derived.locator('[aria-label="Projected cell browser"]')
            projbrowse.get_by_role('button',name='[0]').wait_for()
            projbrowse.get_by_role('button',name='[0]').click()
            assert 'TEST Failed.' in projbrowse.inner_text()
            assert original_text==value.inner_text() and path.read_bytes()==original
        finally:browser.close()
    assert any(body and body.get('mode')=='child_preview' for _,body in calls)
    assert any(body and body.get('mode')=='child_materialize' for _,body in calls)
    assert any(body and body.get('mode')=='child_browse' for _,body in calls)
    assert any(body and body.get('mode')=='projection_preview' for _,body in calls)
    assert any(body and body.get('mode')=='projection_materialize' for _,body in calls)
    assert any(body and body.get('mode')=='projection_browse' for _,body in calls)
    assert not any(url=='/matrix/finalize' for url,_ in calls)
