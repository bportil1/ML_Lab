"""Persistent observed information reports use the existing result-only catalog."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader
from ml_lab.artifacts import discover_internal_artifacts, resolve_internal_artifact
from ml_lab.artifacts.analysis_publication import (
    DIRECTORY, NETWORK_PUBLICATION_SCHEMA, inspect_analysis_publication,
    publish_information_analysis,
)
from ml_lab.structured.network_information import analyze_observed_network
from ml_lab.ui.structured_workbench import read_source
from ml_lab.ui.structured_network_view import association_view
from test_wcs05_collapsible_sections import page
from test_wcs07_shared_matrix import install_readonly_matrix
from test_wcs12_hierarchy_first import _renderer
from test_wcs15_contextual_selectors import source_fixture, render

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'


def arguments(root, path, kind='auto', **options):
    source, meta = read_source(root, path, kind)
    report = analyze_observed_network(source, min_samples=2, **options)
    config = {'source_revision':'sha256:'+meta['sha256'], 'variables':report['variables'],
              'conditioning':report['conditioning'], 'bins':options.get('bins', {}),
              **{k:report['estimator'][k] for k in ('missing_policy','min_samples','min_stratum_samples')}}
    return dict(source=source, metadata=meta, configuration=config, report=report)


def test_publication_reopen_and_stale_lineage(tmp_path, monkeypatch):
    path = tmp_path/'sample.csv'
    path.write_text('a,b,z\nx,u,1\ny,v,1\nx,u,2\ny,v,2\n')
    args = arguments(tmp_path, path.name, conditioning=('z',))
    original = path.read_bytes()
    result = publish_information_analysis(tmp_path, **args)
    assert result == publish_information_analysis(tmp_path, **args)
    desc = result['descriptor']
    relative = desc['primary_path']
    assert desc['observation_kind'] == 'result_only'
    assert desc['producer_schema'] == NETWORK_PUBLICATION_SCHEMA
    # Inspection must not rerun analysis, even when the source is missing.
    import ml_lab.structured.network_information as estimator
    monkeypatch.setattr(estimator, 'analyze_observed_network', lambda *a, **k: pytest.fail('estimator rerun'))
    item, doc, lineage = inspect_analysis_publication(tmp_path, relative)
    assert lineage == 'source_revision_matches'
    assert doc['configuration'] == args['configuration'] and doc['report'] == args['report']
    assert resolve_internal_artifact(tmp_path, primary_path=relative) == item
    assert item in discover_internal_artifacts(tmp_path).artifacts
    for kind in ('auto','json'):
        with pytest.raises(ValueError, match='result, not an observation input'):
            read_source(tmp_path, relative, kind)
    assert path.read_bytes() == original
    path.unlink()
    item, historical, lineage = inspect_analysis_publication(tmp_path, relative)
    assert item.verification.status == 'verified' and lineage != 'source_revision_matches'
    assert historical == doc
    with pytest.raises((ValueError,OSError)):
        publish_information_analysis(tmp_path, **args)
    assert len(list((tmp_path/DIRECTORY).glob('*.analysis.json'))) == 1


def test_population_and_tamper(tmp_path):
    from test_ml_suc_01 import custom_collection
    _, manifest = custom_collection(tmp_path)
    path = manifest.relative_to(tmp_path).as_posix()
    _, meta = read_source(tmp_path, path, 'auto')
    child = next(p for p in meta['populations'] if p['parent'] is not None and p['variables'])
    args = arguments(tmp_path, path, 'internal_xml_population:'+child['id'])
    result = publish_information_analysis(tmp_path, **args)
    relative = result['descriptor']['primary_path']
    item, doc, lineage = inspect_analysis_publication(tmp_path, relative)
    assert lineage == 'source_revision_matches'
    assert doc['source']['kind'] == 'internal_xml_population:'+child['id']
    assert doc['source']['artifact_id'] == meta['internal_publication']['artifact_id']
    saved = tmp_path/relative
    raw = saved.read_bytes()
    saved.write_bytes(raw+b'\n')
    assert inspect_analysis_publication(tmp_path, relative)[0].verification.status == 'changed'
    with pytest.raises(ValueError, match='no overwrite'):
        publish_information_analysis(tmp_path, **args)
    assert saved.read_bytes() == raw+b'\n'
    bad = dict(doc, report={**doc['report'], 'nodes':[{}]})
    badraw = json.dumps(bad).encode()
    broken = saved.parent/(hashlib.sha256(badraw).hexdigest()+'.analysis.json')
    broken.write_bytes(badraw)
    assert any(issue.path == broken.relative_to(tmp_path).as_posix() for issue in discover_internal_artifacts(tmp_path).issues)


def test_reopen_shared_matrix_and_graph_without_fetch(page, tmp_path):
    source, meta = source_fixture(tmp_path)
    args = arguments(tmp_path, meta['path'], meta['kind'])
    result = publish_information_analysis(tmp_path, **args)
    item, doc, _ = inspect_analysis_publication(tmp_path, result['descriptor']['primary_path'])
    data = {'source_revision':doc['source']['revision'],'report':doc['report'],
            'view':association_view(doc['report'], source_revision=doc['source']['revision'])}
    env = Environment(loader=FileSystemLoader(UI/'templates'), autoescape=True)
    html = env.get_template('ml_lab_ui/artifacts.html').render(
        request=SimpleNamespace(blueprint='ml',endpoint='ml.workbench_artifacts',args={},form={},values={}),
        url_for=lambda *a,**kw:'/fixture', workspace_tools=[], workspace_scope='test',
        selected=item.to_dict(), analysis={**doc,'report_schema':doc['report']['schema'],'lineage':'unavailable'},
        saved_network=data, shared_graph_available=True, shared_graph_revision='a', shared_matrix_revision='b',
        report=None, lifecycle=None, structure=None, error=None)
    import re
    html = re.sub(r'<script[^>]*src="[^"]*"[^>]*></script>|<link[^>]*rel="stylesheet"[^>]*>', '', html)
    page.set_content(html)
    page.evaluate('''code=>{const panel=document.querySelector('[data-mlwb-information-network]');
      panel.dataset.sharedGraphUrl=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
      window.calls=0; window.fetch=()=>{window.calls++;throw Error('Unexpected network request')};}''', _renderer().read_text())
    install_readonly_matrix(page)
    page.add_script_tag(content=(UI/'static/ml_lab_structured_network.js').read_text())
    page.wait_for_function('document.querySelectorAll("[data-network-matrix] td").length===25')
    assert page.locator('[data-network-action=compute]').count()==0
    assert 'historical report only' in page.locator('[data-mlwb-information-network]').inner_text()
    page.locator('[data-network-matrix] tbody tr').first.locator('td').nth(1).locator('button').click()
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['id']==doc['report']['pairs'][0]['id']
    page.locator('[data-network-association-view] summary').click()
    page.wait_for_function('!!document.querySelector("[data-network-surface] [data-node-id]")')
    assert page.evaluate('calls')==0


def test_explicit_publication_handler(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from ml_lab.experiments import ExperimentStore, create_workbench_instance, get_workbench_instance
    (tmp_path/'input.csv').write_text('a,b\nx,u\ny,v\nx,u\n')
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    request = SimpleNamespace(method='POST',args={},form={'action':'select','path':'input.csv','kind':'tabular'},headers={},blueprint='ml')
    class Blueprint:
        def route(self,path,**kwargs):
            def register(fn):
                setattr(self,fn.__name__,fn)
                return fn
            return register
        get = post = route
        def ml_lab_workbench_reader(self, owner):
            return get_workbench_instance(owner,ctx['instance_id'])
    fake = SimpleNamespace(Blueprint=Blueprint,request=request,jsonify=lambda obj:obj,
        render_template=lambda template,**kw:kw,url_for=lambda *a,**kw:'/saved')
    monkeypatch.setitem(sys.modules,'flask',fake)
    spec = importlib.util.spec_from_file_location('ml_lab.ui._suc06_test',UI/'workbench_structured_routes.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    routes = Blueprint(); mod.install_structured_routes(routes,name='test',project_root=tmp_path)
    selected,status = routes.workbench_structured(); assert status==200
    revision='sha256:'+selected['source']['sha256']
    request.args={'source_revision':revision,'generation':str(ctx['generation']),'view_binding':selected['view_binding']}
    request.is_json=True
    payload={'source_revision':revision,'min_samples':2}
    request.get_data=lambda **kw:json.dumps(payload)
    request.headers={'X-ML-Lab-Network':'explicit-analysis'}
    first=routes.workbench_structured_network()
    assert 'publication' not in first and not (tmp_path/DIRECTORY).exists()
    request.headers['X-ML-Lab-Publish']='explicit-analysis-publication'
    second=routes.workbench_structured_network()
    assert second['report']==first['report'] and second['publication_url']=='/saved'
    assert second['publication']['verification']['status']=='verified'
    payload['report']=first['report']
    assert routes.workbench_structured_network()[1]==409
    del payload['report']
    del request.args['view_binding']
    assert routes.workbench_structured_network()[1]==409
    request.args['view_binding']='stale'
    assert routes.workbench_structured_network()[1]==409
    assert len(list((tmp_path/DIRECTORY).glob('*.analysis.json')))==1


def test_mounted_saved_report_download_and_reopen(tmp_path):
    from test_iaw07_artifact_browser import client
    path = tmp_path/'sample.csv'
    path.write_text('a,b\nx,u\ny,v\nx,u\n')
    c = client(tmp_path)
    base = '/host/ml/workbench/structured'
    assert c.post(base,data={'action':'select','path':path.name,'kind':'tabular'}).status_code==200
    context = c.get('/host/ml/api/workbench/context').get_json()
    _, meta = read_source(tmp_path,path.name,'tabular')
    revision = 'sha256:'+meta['sha256']
    query = {'source_revision':revision,'generation':context['generation'],'view_binding':context['structured_view_binding']}
    response = c.post(base+'/network',query_string=query,json={'source_revision':revision,'min_samples':2},
        headers={'X-ML-Lab-Network':'explicit-analysis','X-ML-Lab-Publish':'explicit-analysis-publication'})
    assert response.status_code==200
    result=response.get_json()
    descriptor=result['publication']['descriptor']
    url=result['publication_url']
    assert 'Saved information matrix' in c.get(url).get_data(as_text=True)
    download=c.get('/host/ml/workbench/artifacts',query_string={'primary_path':descriptor['primary_path'],
        'artifact_id':descriptor['artifact_id'],'download':'publication'})
    assert download.status_code==200 and download.get_json()['report']==result['report']
    assert 'attachment' in download.headers['Content-Disposition']
    assert c.get('/host/ml/api/workbench/context').get_json()['structured_view_binding']==context['structured_view_binding']


def test_registered_matrix_lineage(tmp_path):
    from test_data_matrix_05f import fixture, request, register_owned_matrix
    source = fixture(tmp_path)
    derived = Path(register_owned_matrix(source, request(source), project_root=tmp_path)['path'])
    args = arguments(tmp_path, derived.relative_to(tmp_path).as_posix(), variables=('identifier','state'))
    saved = publish_information_analysis(tmp_path, **args)['descriptor']['primary_path']
    assert inspect_analysis_publication(tmp_path,saved)[2]=='source_revision_matches'
    lineage=Path(str(derived)+'.provenance.json')
    lineage.write_bytes(lineage.read_bytes()+b'\n')
    item,doc,status=inspect_analysis_publication(tmp_path,saved)
    assert item.verification.status=='verified' and status!='source_revision_matches'
    assert doc['report']==args['report']
    with pytest.raises(ValueError):
        publish_information_analysis(tmp_path,**args)


def test_browser_opt_in_publication_and_failure_retention(page,tmp_path):
    source,meta=source_fixture(tmp_path)
    revision='sha256:'+meta['sha256']
    report=analyze_observed_network(source,min_samples=2)
    data={'source_revision':revision,'report':report,'view':association_view(report,source_revision=revision)}
    page.set_content(render(source,meta))
    page.evaluate('''data=>{window.requests=[];window.fail=false;window.fetch=async(url,opts)=>{
      requests.push(opts.headers); const published=!!opts.headers['X-ML-Lab-Publish'];
      return {ok:true,json:async()=>({...data,...(published?(fail?{publication_error:'disk error'}:{publication_url:'/saved'}):{})})};};}''', data)
    install_readonly_matrix(page)
    page.add_script_tag(content=(UI/'static/ml_lab_structured_network.js').read_text())
    compute=page.locator('[data-network-action=compute]')
    compute.click()
    page.wait_for_function('!document.querySelector("[data-network-action=compute]").disabled')
    assert 'X-ML-Lab-Publish' not in page.evaluate('requests[0]')
    page.locator('[data-network-publish]').check()
    compute.click()
    page.wait_for_function('!document.querySelector("[data-network-action=compute]").disabled')
    assert page.evaluate('requests[1]["X-ML-Lab-Publish"]')=='explicit-analysis-publication'
    assert page.locator('[data-network-publication] a').get_attribute('href')=='/saved'
    page.evaluate('window.fail=true')
    compute.click()
    page.wait_for_function('!document.querySelector("[data-network-action=compute]").disabled')
    assert 'disk error' in page.locator('[data-network-publication]').inner_text()
    assert page.locator('[data-network-matrix] td').count()==25
    assert page.locator('[data-network-action=export]').is_enabled()
