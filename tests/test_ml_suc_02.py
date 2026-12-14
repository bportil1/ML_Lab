"""Exact structured-view pins, recoverable stale controls and selection CAS."""
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlencode
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader

from ml_lab.experiments import (ExperimentStore, create_workbench_instance,
                                select_workbench_dataset, WorkbenchConflict)
from ml_lab.ui.active_logical_dataset import (load_view, save_view, view_binding,
    require_view_binding, StructuredViewConflict, verified_view_selection)
from ml_lab.ui.structured_workbench import read_source

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'


def pin(meta):
    return {key: meta[key] for key in ('path', 'kind', 'sha256')}


def identical_sources(root):
    for name in ('a.csv', 'b.csv'):
        (root / name).write_text('x,y\n1,4\n2,5\n3,6\n')
    a, am = read_source(root, 'a.csv', 'tabular')
    _, bm = read_source(root, 'b.csv', 'tabular')
    assert am['sha256'] == bm['sha256']
    return a, am, bm


def test_binding_distinguishes_exact_location_and_interpretation(tmp_path):
    _, am, bm = identical_sources(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    save_view(store, ctx, 'manual', pin(am), expected_view=None)
    original = load_view(store, ctx)
    token = view_binding(ctx, original)
    assert require_view_binding(ctx, original, binding=token, revision=am['sha256'],
                                generation=ctx['generation']) == token
    save_view(store, ctx, 'manual', pin(bm), expected_view=original)
    current = load_view(store, ctx)
    assert view_binding(ctx, current) != token
    with pytest.raises(StructuredViewConflict, match='changed'):
        require_view_binding(ctx, current, binding=token, revision=am['sha256'], generation=ctx['generation'])
    assert verified_view_selection(store, ctx) == pin(bm)
    _, auto = read_source(tmp_path, 'b.csv', 'auto')
    assert auto['sha256'] == bm['sha256']
    save_view(store, ctx, 'manual', pin(auto), expected_view=current)
    assert view_binding(ctx, load_view(store, ctx)) != view_binding(ctx, current)
    assert view_binding(create_workbench_instance(store), current) != view_binding(ctx, current)
    assert view_binding({**ctx, 'generation': ctx['generation']+1}, current) != view_binding(ctx, current)


def test_compare_and_swap_prevents_slow_source_open_overwrite(tmp_path):
    _, am, bm = identical_sources(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    save_view(store, ctx, 'manual', pin(am), expected_view=None)
    original = load_view(store, ctx)
    save_view(store, ctx, 'manual', pin(bm), expected_view=original)
    with pytest.raises(StructuredViewConflict, match='changed'):
        save_view(store, ctx, 'cleared', None, expected_view=original)
    with pytest.raises(StructuredViewConflict, match='changed'):
        save_view(store, ctx, 'manual', pin(am), expected_view=None)
    assert verified_view_selection(store, ctx) == pin(bm)
    new = select_workbench_dataset(store, ctx['instance_id'], tmp_path/'a.csv', expected_generation=ctx['generation'])
    with pytest.raises(WorkbenchConflict):
        save_view(store, ctx, 'manual', pin(am), expected_view=load_view(store, ctx))
    assert load_view(store, new) is None
    save_view(store, new, 'active', pin(am), expected_view=None)
    active = load_view(store, new)
    assert view_binding(new, active) is not None
    assert view_binding({**new, 'status':'stale'}, active) is None
    assert view_binding({**new, 'status':'stale'}, {**active, 'mode':'manual'}) is not None
    save_view(store, new, 'cleared', None, expected_view=active)
    assert view_binding(new, load_view(store, new)) is None
    with pytest.raises(StructuredViewConflict):
        verified_view_selection(store, new)


def test_template_binds_source_controls_and_recovery(tmp_path):
    source, meta, _ = identical_sources(tmp_path)
    ctx = {'status':'empty', 'generation':0, 'instance_id':'fixture'}
    token = view_binding(ctx, {'mode':'manual', 'selection':pin(meta)})
    env = Environment(loader=FileSystemLoader(UI/'templates'), autoescape=True)
    urls = []
    def url_for(endpoint, **kw):
        urls.append((endpoint, kw))
        return '/fixture/'+endpoint.split('.')[-1]+'?'+urlencode(kw)
    html = env.get_template('ml_lab_ui/workbench_structured.html').render(
        version='test', request=SimpleNamespace(blueprint='ml', endpoint='ml.workbench_structured', args={}, form={}, values={}),
        url_for=url_for, workspace_tools=[], workspace_scope='fixture', section='data',
        selection=pin(meta), source=meta, active_context=ctx, view_mode='manual', view_binding=token,
        selected_fields={}, selector_nodes=[n['id'] for n in source.nodes], model_query_ids=[],
        model_text='', values={}, kinds=[], discovered=[], report=None, chart=[], error=None,
        shared_graph_available=True, shared_graph_revision='abc', graph_controller_revision='abc')
    assert f'data-mlwb-structured-view-binding="{token}"' in html
    assert 'data-mlwb-structured-controls' in html
    assert 'Reopen current structured selection' in html
    assert f'name="view_binding" value="{token}"' in html
    bound = [kw for endpoint, kw in urls if 'source_revision' in kw]
    assert len(bound) >= 10
    assert all(kw['view_binding'] == token and kw['generation'] == 0 for kw in bound)


def test_browser_context_pauses_only_bound_controls():
    node = shutil.which('node')
    if not node:
        pytest.skip('Local Node.js unavailable')
    harness = r'''
const fs=require('fs'), vm=require('vm'), assert=require('assert');
const script=fs.readFileSync(process.argv[1],'utf8');
const listeners={}, header={dataset:{},getAttribute:()=>'/context'},
 banner={dataset:{mlwbStructuredViewGeneration:'3',mlwbStructuredViewBinding:'a'},hidden:true},
 controls=[{inert:false},{inert:false}], recovery={inert:false};
let token='a', fail=false;
const document={visibilityState:'visible',querySelector:()=>header,
 querySelectorAll:s=>s==='[data-mlwb-structured-view-generation]'?[banner]:s==='[data-mlwb-structured-controls]'?controls:[],
 addEventListener:(k,fn)=>listeners[k]=fn};
const window={addEventListener:(k,fn)=>listeners[k]=fn, fetch:()=>fail?Promise.reject(Error('offline')):
 Promise.resolve({ok:true,json:()=>Promise.resolve({status:'empty',generation:3,structured_view_binding:token})})};
vm.runInNewContext(script,{window,document});
const tick=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{await tick();assert(banner.hidden);assert(!controls.some(c=>c.inert));
 token='b';listeners.pageshow();await tick();assert(!banner.hidden);assert(controls.every(c=>c.inert));assert(!recovery.inert);
 fail=true;listeners.pageshow();await tick();assert(controls.every(c=>c.inert));
 fail=false;token='a';listeners.pageshow();await tick();assert(banner.hidden);assert(!controls.some(c=>c.inert));
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    result = subprocess.run([node, '-e', harness, str(UI/'static/ml_lab_workbench_context.js')], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mounted_stale_same_hash_controls_and_recovery(tmp_path):
    from test_iaw07_artifact_browser import client
    _, am, bm = identical_sources(tmp_path)
    c = client(tmp_path)
    url = '/host/ml/workbench/structured'
    context_url = '/host/ml/api/workbench/context'
    before = c.get(context_url).get_json()
    def select(path):
        return c.post(url, data={'action':'select', 'path':path, 'kind':'tabular'})
    first = select('a.csv')
    assert first.status_code == 200
    ctx = c.get(context_url).get_json()
    token = ctx['structured_view_binding']
    assert token and token.encode() in first.data
    query = {'source_revision':'sha256:'+am['sha256'], 'generation':ctx['generation'], 'view_binding':token}
    assert c.get(url+'/graph', query_string=query).status_code == 200
    assert select('b.csv').status_code == 200
    new = c.get(context_url).get_json()
    assert new['generation'] == before['generation'] and new['structured_view_binding'] != token
    assert c.get(url+'/graph', query_string=query).status_code == 409
    assert c.get(url+'/hierarchy', query_string=query).status_code == 409
    stale = {'section':'data','action':'structure','view_revision':am['sha256'], 'view_generation':ctx['generation'], 'view_binding':token}
    response = c.post(url, data=stale)
    assert response.status_code == 400 and b'Reopen current structured selection' in response.data
    assert b'data-graph-payload-url' not in response.data
    assert c.post(url, data={**stale,'action':'clear'}).status_code == 400
    assert c.get(context_url).get_json()['structured_view_binding'] == new['structured_view_binding']
    assert c.get(url).status_code == 200
    assert c.post(url, data={**stale,'view_binding':new['structured_view_binding']}).status_code == 200
    assert c.post(url, data={'action':'clear','view_binding':new['structured_view_binding']}).status_code == 200
    assert c.get(context_url).get_json()['structured_view_binding'] is None
    assert (tmp_path/'a.csv').read_bytes() == (tmp_path/'b.csv').read_bytes()


def test_actual_handlers_with_local_request_double(tmp_path, monkeypatch):
    """Exercise handler logic and real SQLite without claiming Flask HTTP coverage."""
    import importlib.util
    import sys
    from ml_lab.experiments import get_workbench_instance
    from test_ml_suc_01 import custom_collection
    from ml_lab.artifacts import resolve_internal_artifact

    _, am, bm = identical_sources(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    request = SimpleNamespace(method='GET', args={}, form={}, headers={})
    class Blueprint:
        def route(self, path, **kwargs):
            def register(function):
                setattr(self, function.__name__, function)
                return function
            return register
        get = post = route
        def ml_lab_workbench_reader(self, owner):
            return get_workbench_instance(owner, ctx['instance_id'])
    fake = SimpleNamespace(Blueprint=Blueprint, request=request, jsonify=lambda obj: obj,
                           render_template=lambda template, **kw: kw, url_for=lambda *a, **kw: '')
    monkeypatch.setitem(sys.modules, 'flask', fake)
    spec = importlib.util.spec_from_file_location('ml_lab.ui._suc02_handler_test', UI/'workbench_structured_routes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    routes = Blueprint()
    module.install_structured_routes(routes, name='test', project_root=tmp_path)
    def form(action, **kw):
        request.method, request.args, request.form = 'POST', {}, {'action':action, **kw}
        return routes.workbench_structured()
    first, status = form('select', path='a.csv', kind='tabular')
    assert status == 200 and first['source']['path'] == 'a.csv'
    token = first['view_binding']
    second, status = form('select', path='b.csv', kind='tabular')
    assert status == 200 and second['view_binding'] != token
    request.method, request.args = 'GET', {'source_revision':'sha256:'+am['sha256'], 'generation':str(ctx['generation']), 'view_binding':token}
    assert routes.workbench_structured_graph()[1] == 409
    assert routes.workbench_structured_hierarchy()[1] == 409
    stale = {'view_revision':am['sha256'], 'view_generation':str(ctx['generation']), 'view_binding':token}
    blocked, status = form('structure', **stale)
    assert status == 400 and blocked['source'] is None and blocked['report'] is None
    assert form('clear', **stale)[1] == 400
    assert verified_view_selection(store, ctx) == pin(bm)
    request.method, request.args = 'GET', {}
    reopened, status = routes.workbench_structured()
    assert status == 200 and reopened['view_binding'] == second['view_binding']
    ready, status = form('structure', **{**stale,'view_binding':second['view_binding']})
    assert status == 200 and ready['report']['support']['aligned_observation_rows'] == 3
    # Failed opens keep the stored selection and do not render uncommitted data.
    failure, status = form('select', path='missing.json', kind='auto')
    assert status == 400 and failure['source'] is None
    assert verified_view_selection(store, ctx) == pin(bm)
    # Real project-relative collection handoff and child selection, via handlers.
    _, manifest = custom_collection(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    identity = resolve_internal_artifact(tmp_path, primary_path=relative).descriptor.artifact_id
    main, status = form('select_internal', path=relative, artifact_id=identity)
    assert status == 200 and main['source']['path'] == relative
    pop = next(p for p in main['source']['populations'] if p['parent'] is not None)
    child, status = form('select_population', population_id=pop['id'], focus_node=pop['anchor'],
        view_revision=main['source']['sha256'], view_generation=str(ctx['generation']), view_binding=main['view_binding'])
    assert status == 200 and child['source']['population_id'] == pop['id']
    assert child['view_binding'] != main['view_binding']
    assert child['source']['rows'] == pop['records']
    assert child['focus_node'] == pop['anchor']
    returned, status = form('select_population', population_id=main['source']['population_id'],
        focus_node='not an original node', view_revision=child['source']['sha256'],
        view_generation=str(ctx['generation']), view_binding=child['view_binding'])
    assert status == 200 and returned['focus_node'] is None
    assert returned['source']['population_id'] == main['source']['population_id']


def test_structure_only_matrix_disabled_and_linked_population_url_pinned(tmp_path):
    from test_wcs15_contextual_selectors import render
    from test_ml_suc_01 import custom_collection
    (tmp_path/'raw.json').write_text('{"a":[1,2]}')
    source, meta = read_source(tmp_path, 'raw.json', 'auto')
    assert not meta['rows']
    html = render(source, meta)
    assert 'data-network-action="compute" disabled' in html
    assert 'Information matrix unavailable for this population' in html
    assert 'name="action" value="structure"' in html
    _, manifest = custom_collection(tmp_path)
    source, meta = read_source(tmp_path, manifest.relative_to(tmp_path).as_posix(), 'auto')
    ctx = {'status':'empty','instance_id':'fixture','generation':0}
    token = view_binding(ctx, {'mode':'manual','selection':pin(meta)})
    env = Environment(loader=FileSystemLoader(UI/'templates'), autoescape=True)
    urls = []
    html = env.get_template('ml_lab_ui/_cross_population.html').render(source=meta, active_context=ctx,
        view_binding=token, request=SimpleNamespace(blueprint='ml'),
        url_for=lambda endpoint, **kw: urls.append((endpoint, kw)) or '/fixture')
    assert 'data-cross-population' in html
    assert len(urls) == 1 and urls[0][1]['view_binding'] == token
