"""Local Chromium HDM-09 save/list/reopen: real shared viewers, intercepted I/O."""
from __future__ import annotations

import base64
from pathlib import Path
import shutil
import pytest


def test_publish_and_reopen_project_hierarchy_in_offline_chromium(tmp_path):
    pwapi=pytest.importorskip('playwright.sync_api')
    executable=shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:pytest.skip('Local Chromium unavailable; no download attempted')
    from importlib.resources import files
    from ml_lab.data.matrix_owner import preview_owned_matrix
    from ml_lab.data.hierarchical_view import browse_owned_structured_cell
    from ml_lab.data.hierarchical_publication import (
        publish_owned_hierarchical_selection, list_published_hierarchical_artifacts,
        browse_published_hierarchical_artifact,
    )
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
    data-hierarchy-url="/matrix/hierarchy"
    data-hierarchy-publish-url="/matrix/hierarchy/publish"
    data-hierarchy-inventory-url="/project/hierarchies"></section>
    <section id="hierarchical-matrix-browser"></section></body></html>'''
    calls=[];saved_paths={}
    def dispatch(url,body):
        calls.append((url,body))
        try:
            if url=='/matrix/workbench':result=preview_owned_matrix(path,body,header_mode='present')
            elif url=='/matrix/hierarchy':result=browse_owned_structured_cell(path,body,header_mode='present')
            elif url=='/matrix/hierarchy/publish':
                result=publish_owned_hierarchical_selection(
                    path,body['artifact'],project_root=tmp_path,
                    kind=body['kind'],root_index=body['root_index'],plan=body['plan'],
                    header_mode='present',companion_format=body['companion_format'],nested=body['nested'])
                address='/published/'+result['path'].rsplit('/',1)[-2]
                saved_paths[address]=result['path'];result['open_url']=address
            elif url=='/project/hierarchies':
                result=list_published_hierarchical_artifacts(project_root=tmp_path)
                for entry in result['items']:
                    if entry['status']=='verified':
                        entry['open_url']=next(key for key,val in saved_paths.items() if val==entry['path'])
            elif url in saved_paths:
                result=browse_published_hierarchical_artifact(
                    saved_paths[url],body or {'mode':'open_published'},project_root=tmp_path)
            else:raise AssertionError('Unexpected URL: '+url)
            return {'ok':True,'status':200,'payload':result}
        except (ValueError,TypeError,KeyError) as exc:
            return {'ok':False,'status':400,'payload':{'error':str(exc)}}
    def data_js(text):return 'data:text/javascript;base64,'+base64.b64encode(text.encode()).decode()
    with pwapi.sync_playwright() as pw:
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
            cell=grid.locator('tbody tr').first.locator('td').nth(1)
            before=cell.inner_text();cell.click()
            page.get_by_role('button',name='Inspect structured cell').click()
            source=page.locator('#hierarchical-matrix-browser')
            source.get_by_role('button',name='Select current subtree').click()
            source.get_by_role('button',name='Extract selected subtrees').click()
            derived=page.locator('.hdm-detached-artifact')
            derived.get_by_role('button',name='Save child DataMatrix').click()
            derived.get_by_role('button',name='Reopen saved hierarchy').wait_for()
            saved=page.get_by_role('region',name='Saved hierarchical DataMatrices')
            saved.get_by_role('button',name='Load saved hierarchies').click()
            saved.get_by_role('button',name='Open child').wait_for()
            saved.get_by_role('button',name='Open child').click()
            published=page.get_by_role('region',name='Published derived DataMatrix')
            published.get_by_text('4 rows · 6 columns').wait_for()
            published.get_by_role('button',name='Inspect').first.click()
            assert 'read-only' in published.inner_text()
            assert cell.inner_text()==before and path.read_bytes()==original
        finally:browser.close()
    assert any(url=='/matrix/hierarchy/publish' for url,_ in calls)
    assert any(url=='/project/hierarchies' for url,_ in calls)
    assert any(url in saved_paths and body and body.get('mode')=='child_browse' for url,body in calls)
    assert not any(url=='/matrix/finalize' for url,_ in calls)
