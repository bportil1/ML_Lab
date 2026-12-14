"""WCS-12: source topology, exact bindings and real shared renderer interaction."""
import json
import os
from pathlib import Path
from importlib.resources import files

import pytest
from ml_lab.structured import StructuredObject, HierarchicalDataset
from ml_lab.ui.structured_graph_view import make_shared_graph_payload, make_shared_graph_view
from ml_lab.ui.relational_source import population_view
from ml_lab.ui.structured_workbench import read_source
from test_wcs09_relational_contract import fixture, topology
from test_wcs05_collapsible_sections import page

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'


def payload(source, meta):
    result = make_shared_graph_payload(source, fingerprint=meta['sha256'], metadata=meta)
    if 'populations' in meta:
        result['population_context'] = {'selected':meta['population_id'], 'populations':meta['populations'],
                                        'dataset_digest':meta['dataset_digest']}
    return result


def test_branch_aligned_deterministic_positions_and_original_edges():
    raw = topology()
    original = StructuredObject.from_dict(raw)
    view = make_shared_graph_view(original, fingerprint='a'*64)
    pos = {n['id']:n['position'] for n in view['nodes']}
    assert view['display']['layout'] == 'recorded'
    assert pos['P']['x'] == (pos['C']['x']+pos['S']['x'])/2
    assert pos['C']['x'] == pos['G']['x'] and pos['C']['x'] != pos['S']['x']
    assert pos['C']['y'] == pos['S']['y'] < pos['G']['y']
    assert [(e['source'],e['target']) for e in view['edges']] == [(e['source_id'],e['target_id']) for e in original.edges]
    raw['nodes'].reverse(); raw['edges'].reverse()
    reordered = make_shared_graph_view(StructuredObject.from_dict(raw), fingerprint='a'*64)
    assert {n['id']:n['position'] for n in reordered['nodes']} == pos
    assert not view['overlays']['nodes']


def test_forest_and_deep_tree_no_recursive_layout_ceiling():
    raw = topology('forest'); raw['edges'].pop()
    view=make_shared_graph_view(StructuredObject.from_dict(raw), fingerprint='a'*64)
    pos={n['id']:n['position'] for n in view['nodes']}
    assert pos['P']['y']==pos['S']['y'] and pos['P']['x']!=pos['S']['x']
    raw=topology(); n=1501
    raw['nodes']=[{'id':f'n{i}','kind':'node','attributes':{}} for i in range(n)]
    raw['edges']=[{'id':f'e{i}','kind':'contains','source_id':f'n{i}','target_id':f'n{i+1}'} for i in range(n-1)]
    view=make_shared_graph_view(StructuredObject.from_dict(raw), fingerprint='a'*64)
    assert len(view['nodes'])==n and len(view['edges'])==n-1
    assert view['nodes'][-1]['position']['y']==95+(n-1)*185


def test_population_roles_preserve_other_and_merged_bindings():
    raw=fixture()
    raw['populations'][2]['bindings'][0].update(node_ids=['G','S'],merged_sources=True)
    dataset=HierarchicalDataset.from_dict(raw)
    src, meta=population_view(dataset,'dataset.json','auto',population='children')
    graph=payload(src,meta); ctx=graph['hierarchy_context']; nodes=ctx['nodes']
    assert ctx['selected_population']=='children'
    assert nodes['C']['role']=='active_observed' and nodes['C']['eligible_variables']==['x']
    assert nodes['P']['role']=='other_binding' and nodes['P']['eligible_variables']==[]
    assert nodes['G']['anchors']==['grandchildren']
    assert nodes['G']['bindings']==[{'population_id':'grandchildren','variable_id':'x','direct':False}]
    assert nodes['S']['bindings'][0]['population_id']=='grandchildren'
    assert nodes['G']['incoming']==['C'] and nodes['G']['level']==2
    assert not graph['view']['overlays']['nodes']
    _, gm=population_view(dataset,'dataset.json','auto',population='grandchildren')
    assert gm['verified_mappings']==[]
    assert meta['sha256']!=gm['sha256']


@pytest.mark.parametrize('header', ['quantity,duration','/a/b/quantity,/a/b/duration'])
def test_table_mappings_distinguish_grouping_and_observed_nodes(tmp_path,header):
    (tmp_path/'data.csv').write_text(header+'\n10,20\n')
    src,meta=read_source(tmp_path,'data.csv','auto')
    ctx=payload(src,meta)['hierarchy_context']['nodes']
    assert ctx['table']['role']=='structural_only'
    assert sum(n['role']=='active_observed' for n in ctx.values())==2
    assert len([n for n in ctx.values() if n['role']=='structural_only'])==len(src.nodes)-2
    assert all(not n['eligible_variables'] for n in ctx.values() if n['role']=='structural_only')


def test_manual_graph_does_not_guess_observation_binding():
    obj=StructuredObject.from_dict(topology())
    ctx=make_shared_graph_payload(obj,fingerprint='a'*64)['hierarchy_context']
    assert not ctx['mapping_declared']
    assert all(n['role']=='unmapped' and not n['eligible_variables'] for n in ctx['nodes'].values())


def test_verified_xml_populations_graph(tmp_path):
    from test_wcs10_recursive_xml_publication import fixture as xml_fixture, ROOT, EVENT
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    recipe,_=xml_fixture(tmp_path,explode=True)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    src,meta=read_source(tmp_path,relative,'auto')
    g=payload(src,meta)
    assert g['hierarchy_context']['nodes'][ROOT+'/name']['role']=='active_observed'
    assert g['hierarchy_context']['nodes'][EVENT+'/status']['role']=='other_binding'
    child,cm=read_source(tmp_path,relative+'.collection.json','internal_xml_population:events')
    cg=payload(child,cm)
    assert cg['hierarchy_context']['nodes'][EVENT+'/status']['role']=='active_observed'
    assert g['view']['edges']==cg['view']['edges']
    assert g['view']['nodes']==cg['view']['nodes']


def _renderer():
    explicit=os.environ.get('WCS12_SHARED_VIEWER')
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    try:
        resource=files('pah_shared').joinpath('static','interactive_graph_view.mjs')
        if resource.is_file(): return resource
    except (ImportError, ModuleNotFoundError): pass
    pytest.skip('PAH_Shared interactive graph asset unavailable')


HTML='''<form data-graph-population-form><select name="population_id"><option value="parents">parents</option><option value="children">children</option></select><button name="action" value="select_population">Open</button></form>
<div data-mlwb-shared-graph data-graph-auto-open data-graph-payload-url="fixture">
<button data-graph-action="open">Open</button><span data-graph-status></span>
<div data-graph-controls hidden><button data-graph-action="zoom-in">Zoom</button><button data-graph-action="overview">Overview</button><button data-graph-action="context">Context</button><button data-graph-action="close">Close</button><button data-graph-action="export">Export</button></div>
<div data-graph-context-controls hidden><p data-graph-population-status></p></div>
<div data-graph-surface></div>
<div data-graph-context-panel hidden><div data-graph-node-context></div><div data-graph-population-actions></div><pre data-graph-inspector></pre>
<input data-graph-row-search><select data-graph-row-population></select><p data-graph-row-count></p><div data-graph-rows></div><button data-graph-action="previous-records">Prev</button><button data-graph-action="next-records">Next</button></div></div>'''


def test_real_shared_renderer_context_selection_search_and_export(page):
    dataset=HierarchicalDataset.from_dict(fixture())
    src,meta=population_view(dataset,'dataset.json','auto',population='children')
    graph=payload(src,meta)
    # Deliberately long source metadata must remain available in inspector/export.
    graph['inspector']['nodes']['C']['attributes']['long']='q'*10001
    shared=_renderer().read_text(encoding='utf-8')
    page.set_content(HTML)
    page.add_style_tag(content=(UI/'static/ml_lab_hia_visuals.css').read_text())
    page.evaluate('''({graph,shared})=>{
      const root=document.querySelector('[data-mlwb-shared-graph]');
      root.dataset.graphModuleUrl=URL.createObjectURL(new Blob([shared],{type:'text/javascript'}));
      window.fetch=async()=>({ok:true,json:async()=>graph});
      root.addEventListener('mlwb:source-open',e=>{window.actualViewer=e.detail.viewer});
      document.querySelector('form').addEventListener('submit',e=>{e.preventDefault();window.selectedPopulation=new FormData(e.target,e.submitter).get('population_id');});
      const create=URL.createObjectURL.bind(URL); URL.createObjectURL=b=>{if(b.type==='application/json')window.exported=b.text().then(JSON.parse);return create(b);};
      HTMLAnchorElement.prototype.click=function(){};
    }''',{'graph':graph,'shared':shared})
    page.add_script_tag(content=(UI/'static/ml_lab_structured_graph.js').read_text())
    page.wait_for_function('!!window.actualViewer')
    assert page.locator('[data-graph-surface] [data-node-id="C"]').get_attribute('data-mlwb-hierarchy-role')=='active_observed'
    assert page.locator('[data-node-id="P"]').get_attribute('data-mlwb-hierarchy-role')=='other_binding'
    assert page.locator('[data-node-id="P"]').get_attribute('data-mlwb-population-anchor') is not None
    page.evaluate("window.actualViewer.select('node','C')")
    assert 'q'*10001 in page.locator('[data-graph-inspector]').text_content()
    assert 'Selected population variables: x' in page.locator('[data-graph-node-context]').text_content()
    assert page.locator('[data-node-id="C"]').get_attribute('data-mlwb-hierarchy-role')=='active_observed'
    # The current Shared workbench owns these controls; the owner toolbar is
    # deliberately hidden when that API is present. Retain older-viewer coverage.
    zoom = page.locator('[data-graph-action="zoom-in"]')
    if not zoom.is_visible():
        zoom = page.locator('[data-graph-surface]').get_by_role('button', name='Zoom in', exact=True)
    zoom.click()
    assert page.locator('[data-node-id="C"]').get_attribute('data-mlwb-hierarchy-role')=='active_observed'
    page.locator('[data-graph-row-population]').select_option('parents')
    assert page.locator('[data-graph-rows] button').count()==1
    assert page.locator('[data-graph-surface] [data-node-id]').count()==4
    page.locator('[data-graph-rows] button').click()
    page.get_by_role('button',name='Analyze parents').click()
    assert page.evaluate('window.selectedPopulation')=='parents'
    overview = page.locator('[data-graph-action="overview"]')
    if not overview.is_visible():
        overview = page.locator('[data-graph-surface]').get_by_role('button', name='Overview', exact=True)
    overview.click()
    assert page.locator('[data-graph-surface] [data-mlwb-hierarchy-role]').count()==0
    context = page.locator('[data-graph-action="context"]')
    if not context.is_visible():
        context = page.locator('[data-graph-surface]').get_by_role('button', name='Context', exact=True)
    context.click()
    assert page.locator('[data-graph-surface] [data-mlwb-hierarchy-role]').count()==4
    page.locator('[data-graph-action="export"]').click()
    exported=page.evaluate('window.exported')
    assert len(exported['view']['nodes'])==4 and exported['hierarchy_context']==graph['hierarchy_context']
    page.locator('[data-graph-action="close"]').click()
    assert page.locator('[data-graph-surface] svg').count()==0
