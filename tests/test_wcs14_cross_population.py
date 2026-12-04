"""WCS-14: weighted information is defined by record keys, not flattened rows."""
import json
import math
from pathlib import Path

import pytest

from ml_lab.structured import HierarchicalDataset, StructuredContractError, analyze_cross_population
from test_wcs09_relational_contract import fixture, pop, row, cell

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'


def ref(p, v='x'):
    return {'population_id':p,'variable_id':v}


def dataset_raw():
    raw=fixture()
    raw['populations']=[
        pop('parents','P',[row('a',None,cell('A')),row('b',None,cell('B')),row('c',None,cell('C')),row('d',None,cell('D'))]),
        pop('children','C',[row('c1','a',cell('A')),row('c2','a',cell('A')),row('c3','a',cell('A')),row('c4','b',cell('B'))],
            'parents',overrides={'d':'unknown'}),
        pop('grandchildren','G',[row('g1','c1',cell('A')),row('g2','c2',cell('A')),row('g3','c4',cell('B'))],
            'children',overrides={'c3':'unknown'}),
        pop('siblings','S',[row('s1','a',cell('A')),row('s2','a',cell('B'))],'parents')]
    return raw


def run(raw=None, **kwargs):
    args=dict(ancestor='parents',descendant='children',mode='ancestor_descendant',weighting='ancestor_equal',
              left=[ref('parents')],right=[ref('children')],conditioning=[],min_samples=2)
    args.update(kwargs)
    return analyze_cross_population(HierarchicalDataset.from_dict(raw or dataset_raw()), **args)


def test_unequal_counts_change_weighted_entropy_and_mi():
    equal=run(); weighted=run(weighting='descendant_equal')
    expected=-.75*math.log2(.75)-.25*math.log2(.25)
    assert equal['information']['mi_bits']==pytest.approx(1)
    assert weighted['information']['mi_bits']==pytest.approx(expected)
    for result in (equal,weighted):
        assert result['information']['h_y_given_x_bits']==pytest.approx(0)
        assert result['information']['cmi_bits']==pytest.approx(result['information']['mi_bits'])
        assert result['information']['support']['complete_rows']==4
        assert result['information']['support']['represented_ancestors']==2
        assert result['support']['verified_zero_descendant_ancestors']==1
        assert result['support']['ancestors_with_unknown_counts']==1
        assert result['independence_assumed'] is False
        assert result['dataset_digest']==HierarchicalDataset.from_dict(dataset_raw()).digest


def test_counts_and_presence_include_zero_not_unknown():
    result=run(mode='occurrence',right=[])
    assert result['count_distribution']['frequencies']==[{'value':0,'count':1},{'value':1,'count':1},{'value':3,'count':1}]
    assert result['count_distribution']['entropy_bits']==pytest.approx(math.log2(3))
    assert result['presence_distribution']['entropy_bits']==pytest.approx(-(1/3)*math.log2(1/3)-(2/3)*math.log2(2/3))
    assert result['conditional_count_information']['h_y_given_x_bits']==pytest.approx(0)
    assert result['conditional_count_information']['mi_bits']==pytest.approx(math.log2(3))
    assert result['conditional_presence_information']['support']['represented_ancestors']==3
    assert run(mode='occurrence',left=[],right=[])['count_distribution']==result['count_distribution']


def test_multilevel_completeness_and_intermediate_conditioning():
    r=run(descendant='grandchildren',mode='occurrence',right=[])
    assert r['ancestry_path']==['parents','children','grandchildren']
    assert [(x['ancestor_record_id'],x['observed_descendants'],x['exact_descendants']) for x in r['support']['by_ancestor']]==[('a',2,None),('b',1,1),('c',0,0),('d',0,None)]
    assert r['count_distribution']['entropy_bits']==pytest.approx(1)
    r=run(descendant='grandchildren',right=[ref('grandchildren')],conditioning=[ref('children')])
    assert r['information']['mi_bits']==pytest.approx(1)
    assert r['information']['cmi_bits']==pytest.approx(0)
    assert r['information']['support']['complete_rows']==3
    assert r['bindings']['conditioning']==[{'population_id':'children','variable_id':'x','node_id':'C'}]


def test_missing_rows_reweight_after_complete_case_filter():
    raw=dataset_raw()
    raw['populations'][1]['records'][1]['values']['x']={'status':'explicit_null','value':None}
    r=run(raw)
    assert r['information']['mi_bits']==pytest.approx(1)
    assert r['information']['support']['complete_rows']==3
    assert r['support']['excluded_cell_states']==[{'population_id':'children','variable_id':'x','state':'explicit_null','count':1}]
    assert r['support']['by_ancestor'][0]['exact_descendants']==3
    assert r['support']['by_ancestor'][0]['complete_case_rows']==2
    # Count entropy is independent of missing conditioning variables; conditional count uses a smaller cohort.
    raw['populations'][0]['records'][2]['values']['x']={'status':'missing','value':None}
    r=run(raw,mode='occurrence',right=[])
    assert r['count_distribution']['support']==3
    assert r['conditional_count_information']['support']['complete_rows']==2


def test_unknown_coverage_not_zero_and_all_counts_unavailable():
    raw=dataset_raw(); raw['populations'][1]['coverage']={'default':'unknown','by_parent':{}}
    r=run(raw,mode='occurrence',left=[],right=[])
    assert r['count_distribution']=={'status':'insufficient_support','support':0,'entropy_bits':None,'frequencies':[]}
    assert r['support']['ancestors_with_unknown_counts']==4
    assert run(raw)['information']['status']=='ok'  # explicitly observed cohort only


def test_descendant_dependence_conditioned_on_ancestor_xor():
    raw=dataset_raw(); p=raw['populations'][1]
    p['variables'].append('y');p['bindings'].append({'variable_id':'y','node_ids':['C']})
    p['records']=[]
    for parent in ('a','b'):
        for x in (0,1):
            for k in range(3 if parent=='a' else 1):
                r=row(f'{parent}-{x}-{k}',parent,cell(x));r['values']['y']=cell(x ^ (parent=='b'));p['records'].append(r)
    raw['populations']=raw['populations'][:2]
    r=run(raw,mode='descendant_dependence',left=[ref('children')],right=[ref('children','y')],conditioning=[ref('parents')])
    assert r['information']['mi_bits']==pytest.approx(0)
    assert r['information']['cmi_bits']==pytest.approx(1)
    assert r['information']['h_y_given_xz_bits']==pytest.approx(0)
    assert r['information']['h_y_given_z_bits']==pytest.approx(1)


@pytest.mark.parametrize('kwargs,match',[
    ({'ancestor':'children','descendant':'siblings'},'sibling'),
    ({'conditioning':[ref('siblings')]},'outside'),
    ({'conditioning':[ref('parents')]},'disjoint'),
    ({'left':[ref('parents'),ref('parents')]},'duplicate'),
    ({'left':[ref('parents','absent')]},'binding'),
    ({'mode':'occurrence','right':[],'weighting':'descendant_equal'},'equal ancestor'),
    ({'weighting':'auto'},'explicit weighting'),
    ({'min_samples':True},'integer'),
    ({'right':[ref('parents','x')]},'disjoint'),
])
def test_reject_invalid_scopes(kwargs,match):
    with pytest.raises(StructuredContractError,match=match): run(**kwargs)


def test_insufficient_weighted_parent_support_and_unsupported_floats():
    raw=dataset_raw(); raw['populations'][1]['records'].pop();raw['populations']=raw['populations'][:2]
    assert run(raw)['information']['mi_bits'] is None
    assert run(raw,weighting='descendant_equal')['information']['mi_bits']==pytest.approx(0)
    raw['populations'][1]['records'][0]['values']['x']=cell(1.5)
    with pytest.raises(StructuredContractError,match='explicit discretization'):run(raw)


def test_verified_xml_intake_and_revision(tmp_path):
    from test_wcs10_recursive_xml_publication import fixture as xml_fixture
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.ui.structured_workbench import read_source
    recipe,_=xml_fixture(tmp_path,explode=True)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    source,meta=read_source(tmp_path,relative,'auto',include_dataset=True)
    dataset=meta.pop('_hierarchical_dataset')
    assert dataset.digest==meta['dataset_digest']
    json.dumps(meta)
    r=analyze_cross_population(dataset,ancestor='main',descendant='events',mode='occurrence',weighting='ancestor_equal',left=[ref('main','name')],right=[],conditioning=[])
    assert r['count_distribution']['support']==3
    assert r['support']['observed_descendants']==4
    assert r['support']['verified_zero_descendant_ancestors']==1
    assert '_hierarchical_dataset' not in read_source(tmp_path,relative,'auto')[1]
    _,child_meta=read_source(tmp_path,relative+'.collection.json','internal_xml_population:events',include_dataset=True)
    assert child_meta['_hierarchical_dataset'].digest==dataset.digest
    child_path=next(p['table_path'] for p in meta['populations'] if p['id']=='events')
    with (tmp_path/child_path).open('a') as stream: stream.write('\n')
    with pytest.raises(ValueError): read_source(tmp_path,relative,'auto',meta['sha256'],include_dataset=True)


def test_external_descriptor_unknown_counts(tmp_path):
    from test_wcs11_relational_intake import related
    from ml_lab.ui.structured_workbench import read_source
    _,path=related(tmp_path)
    _,meta=read_source(tmp_path,path.name,'auto',include_dataset=True)
    r=analyze_cross_population(meta['_hierarchical_dataset'],ancestor='parents',descendant='children',mode='occurrence',weighting='ancestor_equal',left=[],right=[],conditioning=[])
    assert r['count_distribution']['entropy_bits'] is None
    assert r['support']['ancestors_with_unknown_counts']==2


def test_mounted_route(tmp_path):
    from test_iaw07_artifact_browser import client
    from test_wcs11_relational_intake import related
    from ml_lab.ui.structured_workbench import read_source
    _,path=related(tmp_path); _,meta=read_source(tmp_path,path.name,'auto')
    c=client(tmp_path); url='/host/ml/workbench/structured'
    assert c.post(url,data={'section':'data','action':'select','path':path.name,'kind':'auto'}).status_code==200
    endpoint=url+'/hierarchy/cross-population'
    config=dict(source_revision='sha256:'+meta['sha256'],dataset_digest=meta['dataset_digest'],ancestor='parents',descendant='children',mode='occurrence',weighting='ancestor_equal',left=[],right=[],conditioning=[],min_samples=2)
    headers={'X-ML-Lab-HIA':'explicit-cross-population'}
    assert c.post(endpoint,json=config).status_code==400
    response=c.post(endpoint,json=config,headers=headers)
    assert response.status_code==200, response.get_json()
    assert response.get_json()['report']['count_distribution']['entropy_bits'] is None
    assert c.post(endpoint,json={**config,'dataset_digest':'wrong'},headers=headers).status_code==409
    assert c.post(endpoint,json={**config,'right':[ref('children','x')]},headers=headers).status_code==409
    (tmp_path/'children.tsv').write_text('id\tparent\tx\nC1\tA\t40\n')
    assert c.post(endpoint,json=config,headers=headers).status_code==409


def test_deep_ancestry_no_recursion_or_fixed_depth_limit():
    raw=dataset_raw()
    raw['populations']=[pop('p0','P',[row('a',None,cell('A')),row('b',None,cell('B'))])]
    for i in range(1,1201):
        raw['populations'].append(pop(f'p{i}','C',[row('a','a',cell('A')),row('b','b',cell('B'))],f'p{i-1}'))
    r=run(raw,ancestor='p0',descendant='p1200',left=[ref('p0')],right=[ref('p1200')],conditioning=[ref('p600')])
    assert len(r['ancestry_path'])==1201 and r['information']['mi_bits']==pytest.approx(1)
    assert r['information']['cmi_bits']==pytest.approx(0)
    assert r['support']['by_ancestor'][0]['link_coverage_counts']=={'complete':1200}


def test_more_than_ten_thousand_descendants_no_sampling():
    raw=dataset_raw();raw['populations']=raw['populations'][:2]
    raw['populations'][1]['records']=[row(str(i),'a' if i<10000 else 'b',cell('A' if i<10000 else 'B')) for i in range(10001)]
    r=run(raw)
    assert r['information']['mi_bits']==pytest.approx(1)
    assert r['information']['support']['complete_rows']==10001
    assert r['support']['by_ancestor'][0]['exact_descendants']==10000


from test_wcs05_collapsible_sections import page


def test_browser_linked_scope_and_stale_results(page):
    from jinja2 import Environment, FileSystemLoader
    from types import SimpleNamespace
    from ml_lab.ui.relational_source import population_view
    d=HierarchicalDataset.from_dict(dataset_raw()); _,meta=population_view(d,'related.json','auto')
    env=Environment(loader=FileSystemLoader(UI/'templates'),autoescape=True)
    html=env.get_template('ml_lab_ui/_cross_population.html').render(
        source=meta, request=SimpleNamespace(blueprint='ml'), active_context={'generation':1},
        url_for=lambda *a,**kw:'/fixture')
    page.set_content(html)
    page.add_script_tag(content=(UI/'static/ml_lab_hia_cross_population.js').read_text())
    assert page.locator('[data-cross-ancestor] option').count()==2
    assert page.locator('[data-cross-descendant] option').count()==3
    assert page.locator('[data-cross-right]').is_disabled()
    assert page.locator('[data-cross-weighting]').is_disabled()
    # Actual selector options come from declared population bindings, not names
    # guessed from the graph. No request until the explicit button is pressed.
    first=run(mode='occurrence',left=[],right=[])
    second=run(weighting='descendant_equal')
    page.evaluate('''([first,second])=>{window.calls=[];window.fetch=(_url,options)=>{
      const config=JSON.parse(options.body);window.calls.push(config);
      const response=report=>({ok:true,json:async()=>({source_revision:config.source_revision,configuration:config,report})});
      return config.mode==='occurrence'?new Promise(resolve=>window.release=()=>resolve(response(first))):Promise.resolve(response(second));};}''',[first,second])
    assert page.evaluate('window.calls.length')==0
    page.locator('[data-cross-compute]').click()
    page.locator('[data-cross-mode]').select_option('ancestor_descendant')
    page.locator('[data-cross-weighting]').select_option('descendant_equal')
    assert page.locator('[data-cross-left] option').count()==1
    assert page.locator('[data-cross-right] option').count()==1
    page.locator('[data-cross-left]').select_option(index=0)
    page.locator('[data-cross-right]').select_option(index=0)
    page.locator('[data-cross-compute]').click()
    page.wait_for_function("document.querySelector('[data-cross-summary]').textContent.includes('mi bits')")
    page.evaluate('window.release()')
    result=json.loads(page.locator('[data-cross-report]').text_content())
    assert result['report']['weighting']=='descendant_equal'
    assert result['report']['information']['mi_bits']==pytest.approx(second['information']['mi_bits'])
    assert result['configuration']['left']==[ref('parents')]
    assert result['configuration']['right']==[ref('children')]
    assert page.locator('[data-cross-export]').is_enabled()
    page.locator('[data-cross-ancestor]').select_option('children')
    assert page.locator('[data-cross-descendant] option').count()==1
    assert page.locator('[data-cross-descendant]').input_value()=='grandchildren'
    assert page.locator('[data-cross-results]').is_hidden()
    assert page.locator('[data-cross-export]').is_disabled()
