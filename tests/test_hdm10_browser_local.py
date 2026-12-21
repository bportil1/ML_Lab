"""HDM-10 local Chromium: real shared viewer + ML owner, all traffic intercepted."""
import base64
from pathlib import Path
import shutil
import pytest


def test_verified_xml_subtree_drilldown_detach_offline(tmp_path):
    pwapi=pytest.importorskip('playwright.sync_api')
    executable=shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:pytest.skip('Local Chromium unavailable; never download browsers')
    from test_wcs10_recursive_xml_publication import fixture
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.data.xml_linked_datamatrix import (browse_xml_linked_datamatrix,
        open_verified_xml_linked_datamatrix, make_xml_linked_portable)
    from ml_lab.data.hierarchical_publication import publish_hierarchical_portable
    from importlib.resources import files
    recipe, original=fixture(tmp_path)
    out=tmp_path/'analysis'/'combined.csv';out.parent.mkdir()
    materialize_xml_collection(recipe,out,confirm=True)
    mp=Path(str(out)+'.collection.json')
    before={p.name:p.read_bytes() for p in out.parent.iterdir()}
    calls=[]
    def dispatch(url,body):
        calls.append((url,body))
        try:
            if url=='/collection/hierarchy':
                result=browse_xml_linked_datamatrix(mp,body)
            elif url=='/collection/publish':
                index=open_verified_xml_linked_datamatrix(mp)
                assert body['source']==index.source
                result=publish_hierarchical_portable(make_xml_linked_portable(index,body['node_id']),
                    project_root=tmp_path)
                result['open_url']='/saved-local-hdm'
            else:raise AssertionError('Unexpected owner URL: '+url)
            return {'ok':True,'status':200,'payload':result}
        except (ValueError,TypeError) as exc:return {'ok':False,'status':400,'payload':{'error':str(exc)}}
    def data_js(text):return 'data:text/javascript;base64,'+base64.b64encode(text.encode()).decode()
    shared=files('pah_shared').joinpath('static/linked_datamatrix_viewer.mjs').read_text()
    ui=Path(__file__).resolve().parents[1]/'src/ml_lab/ui/static/ml_lab_xml_linked_datamatrix.js'
    with pwapi.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,
                                   args=['--no-sandbox','--disable-background-networking'])
        try:
            context=browser.new_context(accept_downloads=True)
            context.route('**/*',lambda r:r.abort())
            page=context.new_page()
            page.set_content('<section id="hdm-linked-collection" data-hierarchy-url="/collection/hierarchy" data-publish-url="/collection/publish"></section>')
            page.expose_function('offlineDispatch',dispatch)
            page.evaluate('''(viewer)=>{
              document.getElementById('hdm-linked-collection').dataset.sharedViewerUrl=viewer;
              window.fetch=async(url,options={})=>{
                const response=await offlineDispatch(url,JSON.parse(options.body));
                return {ok:response.ok,status:response.status,json:async()=>response.payload};
              };
            }''',data_js(shared))
            page.add_script_tag(content=ui.read_text())
            root=page.locator('#hdm-linked-collection')
            root.get_by_role('button',name='system · 1 output row(s), 2 children').first.wait_for()
            root.get_by_role('button',name='system · 1 output row(s), 2 children').first.click()
            root.get_by_role('button',name='measurement · 1 output row(s), 2 children').first.click()
            root.get_by_role('button',name='event · 1 output row(s), 0 children').first.click()
            root.get_by_role('heading',name='event · events · 1 output row(s)').wait_for()
            assert 'status' in root.inner_text()
            with page.expect_download() as standard_download:
                root.get_by_role('button',name='Download standard HDM bundle').click()
            assert standard_download.value.suggested_filename=='linked-subtree.hdm.json'
            root.get_by_role('button',name='Save subtree to project').click()
            root.get_by_role('link',name='Open saved hierarchy').wait_for()
            root.get_by_role('button',name='Extract complete subtree').click()
            root.get_by_role('button',name='Download detached JSON').wait_for(state='visible')
            from playwright.sync_api import expect
            expect(root.get_by_role('button',name='Download detached JSON')).to_be_enabled()
            assert 'detached' in root.inner_text().lower()
            with page.expect_download() as download:
                root.get_by_role('button',name='Download detached JSON').click()
            assert download.value.suggested_filename=='linked-datamatrix-subtree.json'
            root.get_by_role('button',name='Return to verified collection').click()
            root.get_by_role('button',name='system · 1 output row(s), 2 children').first.wait_for()
        finally:browser.close()
    assert {name:(out.parent/name).read_bytes() for name in before}==before
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()}==original
    assert any(b.get('mode')=='extract' for _,b in calls)
    assert any(url=='/collection/publish' for url,_ in calls)
