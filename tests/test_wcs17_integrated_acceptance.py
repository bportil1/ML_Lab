"""Cross-phase acceptance using real local files, producer and scientific APIs.

Mounted tests are deliberately separate: a missing optional Flask install must
not be mistaken for acceptance of HTTP or PAH hosting.
"""
import json
from pathlib import Path

import pytest

from ml_lab.artifacts.analysis_publication import publish_analysis, inspect_analysis_publication
from ml_lab.data.feature_dependency import dependency_matrix
from ml_lab.data.feature_explorer import explore_features
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.experiments import ExperimentStore, create_workbench_instance, select_workbench_dataset, get_workbench_instance
from ml_lab.structured import StructuredContractError, analyze_cross_population, analyze_observed_network
from ml_lab.ui.active_logical_dataset import resolve_active_source, save_view, load_view, verified_view_selection
from ml_lab.ui.contextual_hia import contextual_analysis
from ml_lab.ui.structured_graph_view import make_shared_graph_payload
from ml_lab.ui.structured_workbench import read_source
from test_wcs10_recursive_xml_publication import fixture, ROOT, EVENT
from test_wcs11_relational_intake import related
from test_iaw07_artifact_browser import client


def pin(meta):
    return {key: meta[key] for key in ('path', 'kind', 'sha256')}


def select(store, context, table):
    return select_workbench_dataset(store, context['instance_id'], table, expected_generation=context['generation'])


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('scaled,mode,suffix', [(False,'explode','csv'),(True,'nested','tsv')])
def test_xml_export_to_profile_hierarchy_linked_analysis_and_reopen(tmp_path,scaled,mode,suffix):
    recipe,_ = fixture(tmp_path, explode=mode=='explode', nested=mode=='nested')
    target = tmp_path / 'analysis' / 'data' / f'collection.{suffix}'
    exporter = materialize_xml_collection_scaled if scaled else materialize_xml_collection
    exporter(recipe,target,confirm=True,artifact_project_root=tmp_path)
    original = snapshot(tmp_path)
    store = ExperimentStore(tmp_path)
    context = select(store,create_workbench_instance(store),target)
    selection = context['active_dataset']
    assert selection['rows'] == (4 if mode=='explode' else 3)
    assert 'name' in selection['feature_columns']
    assert not any(v.startswith('__source_') or v=='Comments' for v in selection['feature_columns'])
    profile = explore_features(str(target),source_sha256=selection['sha256'])
    matrix = dependency_matrix(profile['relationships'],profile['columns'])
    assert matrix['omitted_count']==0 and profile['sample_limit'] is None
    assert {c['name'] for c in profile['columns']} == set(selection['column_names'])
    source,meta = resolve_active_source(tmp_path,context)
    assert meta['population_id']=='main' and len(source.observations)==3
    save_view(store,context,'active',pin(meta))
    child,cm = read_source(tmp_path,meta['path'],'internal_xml_population:events',include_dataset=True)
    dataset = cm.pop('_hierarchical_dataset')
    assert dataset.digest==meta['dataset_digest']
    assert [(p['population_id'],len(p['records'])) for p in dataset.populations]==[('main',3),('measurements',3),('events',4)]
    main_graph = make_shared_graph_payload(source,fingerprint=meta['sha256'],metadata=meta)
    child_graph = make_shared_graph_payload(child,fingerprint=cm['sha256'],metadata=cm)
    assert main_graph['view']['edges']==child_graph['view']['edges']
    assert main_graph['hierarchy_context']['nodes'][EVENT+'/status']['role']=='other_binding'
    assert child_graph['hierarchy_context']['nodes'][EVENT+'/status']['role']=='active_observed'
    result = contextual_analysis(child,cm,node_id=EVENT+'/status',scope='atomic',min_samples=2)
    assert result['report']['status_counts']=={'present':1,'empty':1,'missing':1,'explicit_null':1}
    linked = analyze_cross_population(dataset,ancestor='main',descendant='events',mode='occurrence',weighting='ancestor_equal',left=[],right=[],conditioning=[],min_samples=2)
    assert linked['count_distribution']['support']==3
    assert linked['support']['verified_zero_descendant_ancestors']==1
    assert linked['support']['observed_descendants']==4
    assert json.loads(json.dumps(linked,allow_nan=False))==linked
    config = {'source_revision':'sha256:'+cm['sha256'],'context':result['context']}
    pub = publish_analysis(tmp_path,source=child,metadata=cm,configuration=config,report=result['report'])
    item,doc,lineage = inspect_analysis_publication(tmp_path,pub['descriptor']['primary_path'])
    assert item.verification.status=='verified' and lineage=='publication_matches'
    assert doc['report']==result['report'] and doc['configuration']==config
    save_view(store,context,'active',pin(cm))
    reopened=ExperimentStore(tmp_path)
    assert verified_view_selection(reopened,context)==pin(cm)
    assert read_source(tmp_path,cm['path'],cm['kind'],cm['sha256'])[0].to_json()==child.to_json()
    assert all(p.read_bytes()==content for p,content in original.items())
    other=tmp_path/'other.csv';other.write_text('x,y\n0,1\n1,0\n')
    second=select(store,create_workbench_instance(store),other)
    assert load_view(store,second) is None
    assert verified_view_selection(store,context)==pin(cm)
    changed=select(store,context,other)
    assert load_view(store,changed) is None
    assert get_workbench_instance(store,second['instance_id'])['active_dataset']['path']=='other.csv'
    # A change to a descendant table invalidates every population's original pin.
    member=next(p['table_path'] for p in cm['populations'] if p['id']=='events')
    with (tmp_path/member).open('a') as f: f.write('\n')
    for old in (meta,cm):
        with pytest.raises(ValueError): read_source(tmp_path,old['path'],old['kind'],old['sha256'])
    assert inspect_analysis_publication(tmp_path,pub['descriptor']['primary_path'])[2]=='publication_changed_or_unverified'


@pytest.mark.parametrize('header,adapter', [('x,y','tabular'),('/root/a/x,/root/a/y','header_hierarchy')])
def test_tabular_profile_and_contextual_information_share_source(tmp_path,header,adapter):
    path=tmp_path/'data.csv'; path.write_text(header+'\n0,0\n1,1\n0,0\n1,1\n')
    store=ExperimentStore(tmp_path);ctx=select(store,create_workbench_instance(store),path)
    profile=explore_features(str(path),source_sha256=ctx['active_dataset']['sha256'])
    source,meta=resolve_active_source(tmp_path,ctx)
    assert meta['detected_adapter']==adapter and len(source.observations)==4
    assert {c['name'] for c in profile['columns']}==set(meta['variables'])
    node=meta['verified_mappings'][0]['node_id']
    result=contextual_analysis(source,meta,node_id=node,scope='atomic',min_samples=2)
    assert result['report']['entropy']['bits']==pytest.approx(1)
    network=analyze_observed_network(source,min_samples=2)
    assert len(network['pairs'])==1 and network['pairs'][0]['value_bits']==pytest.approx(1)
    assert path.read_text()==header+'\n0,0\n1,1\n0,0\n1,1\n'


def test_external_and_native_structures_do_not_invent_observations(tmp_path):
    _,descriptor=related(tmp_path)
    _,meta=read_source(tmp_path,descriptor.name,'auto',include_dataset=True)
    dataset=meta['_hierarchical_dataset']
    report=analyze_cross_population(dataset,ancestor='parents',descendant='children',mode='occurrence',weighting='ancestor_equal',left=[],right=[],conditioning=[])
    assert report['count_distribution']['support']==0
    assert report['count_distribution']['entropy_bits'] is None
    for name,text in [('native.xml','<a><b>1</b><b>2</b></a>'),('native.json','{"a":{"b":[1,2]}}')]:
        p=tmp_path/name;p.write_text(text)
        source,m=read_source(tmp_path,name,'auto')
        assert source.nodes and not source.observations and m['rows']==0
        assert p.read_text()==text


def test_typed_preview_explicit_budget_and_large_snapshot(tmp_path):
    from ml_lab.data.xml_ingest import inspect_xml_structure
    from ml_lab.data.xml_typed_representation import build_typed_recipe,XmlTypedRepresentationError
    from ml_lab.data.xml_typed_records import preview_typed_xml_records
    from ml_lab.data.xml_typed_artifacts import persist_typed_preview,read_typed_preview
    path=tmp_path/'typed.xml'
    path.write_text('<root><record><x>'+'<v/>'*10001+'</x></record>'+'<record><x/></record>'*210+'</root>')
    before=path.read_bytes(); structure=inspect_xml_structure(path)
    recipe=build_typed_recipe(record_root_canonical_path='/root/record',variables={'/root/record/x':'object'})
    preview=preview_typed_xml_records(path,structure,recipe,max_records=205)
    assert preview['preview_record_count']==205 and preview['source_record_count']==211 and preview['truncated']
    saved=persist_typed_preview(tmp_path,preview,recipe=recipe)
    assert read_typed_preview(tmp_path,saved['artifact_id'])['preview']==preview
    with pytest.raises(XmlTypedRepresentationError):
        preview_typed_xml_records(path,structure,recipe,max_records=1,max_nodes_per_value=2000)
    assert path.read_bytes()==before


def test_mounted_end_to_end_and_stale_report_rejection(tmp_path,monkeypatch):
    # Real Flask test client; skips only when optional Flask is unavailable.
    c=client(tmp_path)
    recipe,_=fixture(tmp_path)
    path=tmp_path/'analysis/data/collection.csv'
    materialize_xml_collection(recipe,path,confirm=True,artifact_project_root=tmp_path)
    base='/host/ml';url=base+'/workbench/structured'
    store=ExperimentStore(tmp_path)
    ctx=select(store,c.get(base+'/api/workbench/context').get_json(),path)
    assert c.get(base+'/workbench/feature-profiling/json').status_code==200
    assert c.get(url).status_code==200
    graph=c.get(url+'/graph').get_json()
    assert graph['population_context']['selected']=='main'
    revision=graph['view']['source_revision']
    data={'source_revision':revision,'dataset_digest':graph['population_context']['dataset_digest'],'ancestor':'main','descendant':'events','mode':'occurrence','weighting':'ancestor_equal','left':[],'right':[],'conditioning':[],'min_samples':2}
    response=c.post(url+'/hierarchy/cross-population',json=data,headers={'X-ML-Lab-HIA':'explicit-cross-population'})
    assert response.status_code==200 and response.get_json()['report']['count_distribution']['support']==3
    form={'section':'data','action':'select_population','population_id':'events','view_revision':revision[7:],'view_generation':ctx['generation']}
    assert c.post(url,data=form).status_code==200
    graph=c.get(url+'/graph').get_json()
    assert graph['population_context']['selected']=='events'
    revision=graph['view']['source_revision']
    request={'source_revision':revision,'node_id':EVENT+'/status','scope':'atomic','min_samples':2}
    headers={'X-ML-Lab-HIA':'explicit-contextual-analysis','X-ML-Lab-Publish':'explicit-analysis-publication'}
    response=c.post(url+'/hierarchy/contextual',json=request,headers=headers)
    assert response.status_code==200 and response.get_json()['publication']['verification']['status']=='verified'
    # Simulate another tab switching the active dataset inside a long estimator.
    from ml_lab.ui import workbench_structured_routes as routes
    original=routes.contextual_analysis
    other=tmp_path/'other.csv';other.write_text('x\n1\n2\n')
    def switch(*args,**kwargs):
        report=original(*args,**kwargs)
        select(store,ctx,other)
        return report
    monkeypatch.setattr(routes,'contextual_analysis',switch)
    before=snapshot(tmp_path/'artifacts/hia_analysis')
    response=c.post(url+'/hierarchy/contextual',json=request,headers=headers)
    assert response.status_code==409 and 'report' not in response.get_json()
    assert snapshot(tmp_path/'artifacts/hia_analysis')==before


def test_association_view_keeps_complete_variable_label(tmp_path):
    from ml_lab.ui.structured_network_view import association_view
    long_name='/root/'+('path/'*60)+'quantity'
    p=tmp_path/'data.csv';p.write_text(long_name+',x\n0,0\n1,1\n0,0\n1,1\n')
    source,meta=read_source(tmp_path,p.name,'auto')
    report=analyze_observed_network(source,min_samples=2)
    view=association_view(report,source_revision='sha256:'+meta['sha256'])
    assert {n['label'] for n in view['nodes']}=={long_name,'x'}
