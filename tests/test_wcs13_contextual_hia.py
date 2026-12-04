"""WCS-13: exact graph-selected scopes, population-safe estimators and stale UI guards."""
import json
from pathlib import Path
import pytest
from ml_lab.structured import StructuredContractError
from ml_lab.ui.contextual_hia import contextual_analysis
from ml_lab.ui.structured_workbench import read_source
from test_hia05_neighbor_relationships import fixture
from test_wcs05_collapsible_sections import page

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
MAPPINGS = [{'node_id': n, 'variable_id': v} for n, v in [('root','x'),('left','y'),('right','z')]]
META = {'verified_mappings': MAPPINGS, 'population_id': 'one'}


def run(source, node, scope, metadata=META, **kw):
    return contextual_analysis(source, metadata, node_id=node, scope=scope, **kw)


def test_all_scopes_use_existing_estimators_and_exact_members():
    source = fixture(); original = source.to_json()
    atomic = run(source,'left','atomic')
    assert atomic['report']['entropy']['bits']==pytest.approx(1)
    assert atomic['context']['mappings']==[MAPPINGS[1]]
    neighbors = run(source,'root','neighbors')
    assert [x['node_id'] for x in neighbors['report']['relationships']]==['left','right']
    assert neighbors['report']['relationships'][0]['mutual_information']['mi_bits']==pytest.approx(1)
    branch = run(source,'left','branch')
    assert set(branch['context']['scope_node_ids'])=={'left','nested'}
    assert branch['context']['unmapped_node_ids']==['nested']
    assert branch['report']['branch_information']['joint_entropy_bits']==pytest.approx(1)
    level = run(source,'left','level')
    assert level['report']['level_information']['total_correlation_bits']==pytest.approx(1)
    assert level['context']['mappings']==MAPPINGS[1:]
    conditional = run(source,'left','conditional_level')
    assert conditional['context']['preceding_mappings']==MAPPINGS[:1]
    assert conditional['report']['level_conditioned_information']['level_conditional_entropy_bits']==pytest.approx(0)
    assert not conditional['context']['independence_assumed']
    network=run(source,'root','network')
    assert network['report']['network_information']['joint_entropy_bits']==pytest.approx(1)
    assert network['context']['unmapped_node_ids']==['nested']
    assert source.to_json()==original
    for result in [atomic,neighbors,branch,level,conditional,network]:
        assert result['context']['population_id']=='one'
        assert not result['context']['cross_population']
        assert json.loads(json.dumps(result,allow_nan=False))==result


def test_grouping_and_absent_bindings_do_not_invent_entropy():
    source=fixture()
    metadata={'verified_mappings':MAPPINGS[1:]}
    assert run(source,'root','atomic',metadata)['report'] is None
    assert run(source,'root','branch',metadata)['report']['branch_information']['joint_entropy_bits']==pytest.approx(1)
    assert 'No directly adjacent' in run(source,'left','neighbors',metadata)['context']['reason']
    assert 'No eligible observed' in run(source,'nested','branch',metadata)['context']['reason']
    assert 'No verified' in run(source,'root','atomic',{})['context']['reason']
    assert 'earlier levels' in run(source,'left','conditional_level',metadata)['context']['reason']


@pytest.mark.parametrize('mappings', [MAPPINGS+[{'node_id':'left','variable_id':'z'}], MAPPINGS+[{'node_id':'nested','variable_id':'y'}]])
def test_ambiguous_scope_rejected_without_dropping_columns(mappings):
    result=run(fixture(),'root','network',{'verified_mappings':mappings})
    assert result['report'] is None and 'Ambiguous' in result['context']['reason']
    assert len(result['context']['mappings'])==len(mappings)


def test_float_entropy_and_insufficient_support_are_not_zero():
    source=fixture(x=[.1,.2,.3,.4],y=[.1,.2,.3,.4],z=[0,0,1,1])
    report=run(source,'root','atomic')['report']
    assert report['entropy']['bits'] is None
    assert report['entropy']['status']=='float_requires_explicit_binning'
    assert report['numeric']['statistics']['mean']==pytest.approx(.25)
    neighbor=run(source,'root','neighbors')['report']['relationships'][0]
    assert neighbor['mutual_information']['mi_bits'] is None
    assert neighbor['correlations']['pearson']==pytest.approx(1)
    assert run(source,'right','atomic',min_samples=100)['report']['entropy']['status']=='insufficient_samples'


def test_invalid_requests():
    for node,scope,minimum in [('missing','atomic',2),('root','unknown',2),('root','atomic',True),('root','atomic',1)]:
        with pytest.raises(StructuredContractError): run(fixture(),node,scope,min_samples=minimum)


def test_verified_xml_population_boundaries_and_publication(tmp_path):
    from test_wcs10_recursive_xml_publication import fixture as xml_fixture, ROOT, EVENT
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.artifacts.analysis_publication import publish_analysis
    recipe,_=xml_fixture(tmp_path,explode=True)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    main,meta=read_source(tmp_path,relative,'auto')
    assert run(main,EVENT+'/status','atomic',meta)['report'] is None
    child,cm=read_source(tmp_path,relative+'.collection.json','internal_xml_population:events')
    result=run(child,EVENT+'/status','atomic',cm)
    assert result['context']['aligned_rows']==4
    assert result['context']['population_id']=='events'
    assert result['report']['status_counts']=={'empty':1,'explicit_null':1,'missing':1,'present':1}
    assert run(child,ROOT+'/name','atomic',cm)['report'] is None
    network=run(child,ROOT,'network',cm)
    assert network['context']['mappings']==cm['verified_mappings']
    config={'source_revision':'sha256:'+cm['sha256'],'context':result['context']}
    pub=publish_analysis(tmp_path,source=child,metadata=cm,configuration=config,report=result['report'])
    assert pub['verification']['status']=='verified'


def test_path_encoded_csv_group_and_level(tmp_path):
    (tmp_path/'data.csv').write_text('/a/b/x,/a/b/y,/a/c/z\n0,0,1\n1,1,1\n')
    source,meta=read_source(tmp_path,'data.csv','auto')
    mapped={m['variable_id']:m['node_id'] for m in meta['verified_mappings']}
    result=run(source,mapped['/a/b/x'],'level',meta)
    assert len(result['context']['mappings'])==3
    assert result['report']['level_information']['joint_entropy_bits']==pytest.approx(1)


def test_mounted_route_rejects_stale_and_untrusted_mapping(tmp_path):
    from test_iaw07_artifact_browser import client
    (tmp_path/'data.csv').write_text('/a/x,/a/y\n0,0\n1,1\n')
    c=client(tmp_path); url='/host/ml/workbench/structured'
    assert c.post(url,data={'section':'data','action':'select','path':'data.csv','kind':'auto'}).status_code==200
    graph=c.get(url+'/graph').get_json(); revision=graph['view']['source_revision']
    node=graph['binding_contract']['verified_mappings'][0]['node_id']
    endpoint=url+'/hierarchy/contextual'; data={'source_revision':revision,'node_id':node,'scope':'level','min_samples':2}
    headers={'X-ML-Lab-HIA':'explicit-contextual-analysis'}
    assert c.post(endpoint,json=data).status_code==400
    result=c.post(endpoint,json=data,headers=headers)
    assert result.status_code==200 and result.get_json()['report']['level_information']['joint_entropy_bits']==pytest.approx(1)
    assert c.post(endpoint,json={**data,'mappings':[]},headers=headers).status_code==409
    assert c.post(endpoint,json={**data,'source_revision':'sha256:'+'0'*64},headers=headers).status_code==409


HTML='''<div data-mlwb-shared-graph data-hia-context-url="fixture"><section data-hia-context hidden>
<p data-hia-context-selection></p><input data-hia-context-min value="2" type="number">
<button data-hia-context-scope="atomic">Node</button><button data-hia-context-scope="level">Level</button>
<p data-hia-context-status></p><div data-hia-context-results hidden><div data-hia-context-summary></div>
<div data-hia-context-tables></div><pre data-hia-context-report></pre><button data-hia-context-export>Export</button></div></section></div>'''


def test_browser_selection_explicit_compute_and_stale_response(page):
    source=fixture(); revision='sha256:'+'a'*64
    first=run(source,'root','atomic'); second=run(source,'left','level')
    from ml_lab.structured import source_sha256
    graph={'view':{'source_revision':revision}, 'binding_contract':{'source_digest':source_sha256(source)},
           'inspector':{'nodes':{'root':{'label':'Root'},'left':{'label':'Left'}}},
           'hierarchy_context':{'nodes':{'root':{'level':0,'eligible_variables':['x']},'left':{'level':1,'eligible_variables':['y']}}}}
    page.set_content(HTML)
    page.add_script_tag(content=(UI/'static/ml_lab_hia_context.js').read_text())
    page.evaluate('''({graph,revision,first,second})=>{
      const root=document.querySelector('[data-mlwb-shared-graph]'); window.calls=[];
      window.emit=(name,detail)=>root.dispatchEvent(new CustomEvent(name,{detail}));
      window.select=id=>window.emit('mlwb:graph-select',{source_revision:revision,kind:'node',id});
      window.fetch=(_url,options)=>{const body=JSON.parse(options.body);window.calls.push(body);
        return body.scope==='atomic' ? new Promise(resolve=>window.release=()=>resolve({ok:true,json:async()=>({...first,source_revision:revision})})) : Promise.resolve({ok:true,json:async()=>({...second,source_revision:revision})});};
      window.emit('mlwb:source-open',{payload:graph});window.select('root');
    }''',{'graph':graph,'revision':revision,'first':first,'second':second})
    assert page.evaluate('window.calls.length')==0
    page.get_by_role('button',name='Node').click()
    page.evaluate("window.select('left')")
    page.get_by_role('button',name='Level').click()
    page.wait_for_function("document.querySelector('[data-hia-context-summary]').textContent.includes('joint entropy bits')")
    page.evaluate('window.release()')
    assert 'Left' in page.locator('[data-hia-context-selection]').text_content()
    assert json.loads(page.locator('[data-hia-context-report]').text_content())['context']['scope']=='level'
    page.evaluate("window.emit('mlwb:graph-select',{source_revision:'sha256:'+'a'.repeat(64),kind:'edge',id:'e1'})")
    assert page.locator('[data-hia-context-results]').is_hidden()
    assert page.get_by_role('button',name='Level').is_disabled()


def test_occurrence_only_population_is_not_a_value_sample(tmp_path):
    from test_iaw06_xml_hia_bridge import collection, MANIFEST
    collection(tmp_path, only_tags=True)
    source,meta=read_source(tmp_path,MANIFEST,'auto')
    result=run(source,source.nodes[0]['id'],'network',meta)
    assert result['context']['population_records']==4
    assert result['context']['aligned_rows']==0
    assert result['report'] is None
    assert 'No aligned' in result['context']['reason']


def test_real_graph_selection_uses_contextual_inspector(page):
    from test_wcs12_hierarchy_first import _renderer, HTML as graph_html
    from ml_lab.ui.structured_graph_view import make_shared_graph_payload
    from ml_lab.structured import source_sha256
    source=fixture(); revision='sha256:'+'a'*64
    payload=make_shared_graph_payload(source,fingerprint='a'*64,metadata=META)
    payload['binding_contract']={'source_digest':source_sha256(source)}
    result=run(source,'left','atomic')
    # Both controllers receive the real PAH_Shared graph-selection event.
    section=HTML[HTML.index('<section'):HTML.rindex('</div>')]
    page.set_default_timeout(5000)
    page.set_content(graph_html[:graph_html.rindex('</div>')].replace('data-graph-auto-open','')+section+'</div>')
    page.evaluate('''({payload,shared,result,revision})=>{
      const root=document.querySelector('[data-mlwb-shared-graph]');
      root.dataset.graphModuleUrl=URL.createObjectURL(new Blob([shared],{type:'text/javascript'}));
      root.dataset.hiaContextUrl='analysis';
      window.calls=[];
      window.fetch=async(url,options)=>{
        if(url==='analysis'){window.calls.push(JSON.parse(options.body));return {ok:true,json:async()=>({...result,source_revision:revision})};}
        return {ok:true,json:async()=>payload};
      };
      root.addEventListener('mlwb:source-open',e=>window.actualViewer=e.detail.viewer);
    }''',{'payload':payload,'shared':_renderer().read_text(),'result':result,'revision':revision})
    page.add_script_tag(content=(UI/'static/ml_lab_hia_context.js').read_text())
    page.add_script_tag(content=(UI/'static/ml_lab_structured_graph.js').read_text())
    page.locator('[data-graph-action="open"]').click()
    page.wait_for_function('!!window.actualViewer')
    page.evaluate("window.actualViewer.select('node','left')")
    assert page.evaluate('window.calls.length')==0
    page.get_by_role('button',name='Node',exact=True).click()
    page.wait_for_function("document.querySelector('[data-hia-context-summary]').textContent.includes('Entropy (bits)')")
    assert page.evaluate('window.calls[0].node_id')=='left'
    assert page.get_by_role('table',name='Observed scalar distribution').locator('tbody tr').count()==2
    page.locator('[data-graph-action="close"]').click()
    assert page.locator('[data-hia-context]').is_hidden()
