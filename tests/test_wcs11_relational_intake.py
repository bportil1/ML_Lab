import json
import pytest
from ml_lab.artifacts.xml_relational_intake import resolve_xml_relational_dataset
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.structured import StructuredContractError, bind_observations, atomic_node_statistics
from ml_lab.ui.structured_workbench import read_source
from ml_lab.ui.internal_artifact_selection import enforce_verified_mappings
from ml_lab.ui.relational_source import RELATED_SCHEMA
from test_wcs10_recursive_xml_publication import fixture, ROOT, EVENT


@pytest.mark.parametrize('scaled,suffix', [(False,'csv'),(True,'tsv')])
@pytest.mark.parametrize('explode', [False,True])
def test_verified_recursive_populations(tmp_path,scaled,suffix,explode):
    recipe,_ = fixture(tmp_path,explode=explode)
    relative = f'analysis/data/collection.{suffix}'
    exporter = materialize_xml_collection_scaled if scaled else materialize_xml_collection
    exporter(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    manifest = relative+'.collection.json'
    before = {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    dataset = resolve_xml_relational_dataset(tmp_path,primary_path=manifest)
    assert [(p['population_id'],len(p['records'])) for p in dataset.populations] == [('main',3),('measurements',3),('events',4)]
    parent = next(r for r in dataset.population('main')['records'] if r['values']['name']['value']=='B')
    assert dataset.child_support('measurements',parent['observation_id'])['exact_count']==0
    assert {r['parent_record_id'] for r in dataset.population('events')['records']} <= {r['observation_id'] for r in dataset.population('measurements')['records']}
    events = dataset.population('events')['records']
    assert {r['values']['status']['status'] for r in events}=={'present','missing','explicit_null','empty'}
    src,meta=read_source(tmp_path,relative,'auto')
    assert meta['population_id']=='main' and len(src.observations)==3
    child,cm=read_source(tmp_path,manifest,'internal_xml_population:events')
    assert cm['dataset_digest']==meta['dataset_digest'] and cm['sha256']!=meta['sha256']
    assert cm['verified_mappings']==[{'node_id':EVENT+'/status','variable_id':'status'}]
    assert len(bind_observations(child,dataset.binding_plan('events')).rows)==4
    assert atomic_node_statistics(child,node_id=EVENT+'/status',variable_id='status',min_samples=2)['source_digest']
    with pytest.raises(StructuredContractError,match='eligible verified'):
        enforce_verified_mappings(cm,{'node_id':ROOT+'/name','variable_id':'name'})
    with pytest.raises(StructuredContractError,match='changed'):
        read_source(tmp_path,manifest,cm['kind'],meta['sha256'])
    assert read_source(tmp_path,manifest,cm['kind'],cm['sha256'])[1]['sha256']==cm['sha256']
    assert before=={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    child_path=next(p['table_path'] for p in cm['populations'] if p['id']=='events')
    with (tmp_path/child_path).open('a') as stream: stream.write('\n')
    with pytest.raises(ValueError): read_source(tmp_path,manifest,cm['kind'],cm['sha256'])


def related(tmp_path):
    (tmp_path/'parents.csv').write_text('id,name\nA,alpha\nB,beta\n')
    (tmp_path/'children.tsv').write_text('id\tparent\tx\nC1\tA\t10\nC2\tA\t\n')
    descriptor={'schema':RELATED_SCHEMA,'tables':[
        {'name':'parents','path':'parents.csv','record_key':'id','parent':None,'variables':['name']},
        {'name':'children','path':'children.tsv','record_key':'id','parent':{'table':'parents','key':'parent'},'variables':['x']}]}
    path=tmp_path/'related.json';path.write_text(json.dumps(descriptor))
    return descriptor,path


def test_explicit_external_tables_and_revision(tmp_path):
    descriptor,path=related(tmp_path)
    from ml_lab.ui.relational_source import read_related_tables
    dataset=read_related_tables(tmp_path,descriptor,descriptor_path=path.name,descriptor_sha256='test')
    assert dataset.child_support('children','B')=={'coverage':'unknown','observed_count':0,'exact_count':None}
    src,meta=read_source(tmp_path,path.name,'auto')
    child,cm=read_source(tmp_path,path.name,'related_population:children')
    assert cm['dataset_digest']==meta['dataset_digest']
    assert child.observations[1]['values']['x']['status']=='empty'
    assert len(child.observations)==2 and cm['variables']==['x']
    (tmp_path/'parents.csv').write_text('id,name\nA,changed\nB,beta\n')
    with pytest.raises(StructuredContractError,match='changed'):
        read_source(tmp_path,path.name,cm['kind'],cm['sha256'])


@pytest.mark.parametrize('rows', ['C1\tZ\t10\n','C1\tA\t10\nC1\tA\t20\n','\tA\t10\n','C1\t\t10\n'])
def test_external_invalid_keys(tmp_path,rows):
    _,path=related(tmp_path)
    (tmp_path/'children.tsv').write_text('id\tparent\tx\n'+rows)
    with pytest.raises(ValueError): read_source(tmp_path,path.name,'auto')


def test_external_no_symlink_or_escape(tmp_path):
    descriptor,path=related(tmp_path)
    (tmp_path/'alias.csv').symlink_to(tmp_path/'parents.csv')
    for bad in ('alias.csv','../parents.csv'):
        descriptor['tables'][0]['path']=bad;path.write_text(json.dumps(descriptor))
        with pytest.raises(ValueError): read_source(tmp_path,path.name,'auto')


def test_mounted_population_switch(tmp_path):
    from test_iaw07_artifact_browser import client
    recipe,_=fixture(tmp_path)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    c=client(tmp_path); url='/host/ml/workbench/structured'
    assert c.post(url,data={'section':'data','action':'select','path':relative,'kind':'auto'}).status_code==200
    _,meta=read_source(tmp_path,relative,'auto')
    ctx=c.get('/host/ml/api/workbench/context').get_json()
    data={'section':'data','action':'select_population','population_id':'events','view_revision':meta['sha256'],'view_generation':ctx['generation']}
    assert c.post(url,data=data).status_code==200
    assert c.get(url+'/graph',query_string={'source_revision':'sha256:'+meta['sha256'],'generation':ctx['generation']}).status_code==409
    graph=c.get(url+'/graph').get_json()
    assert graph['population_context']['selected']=='events'
    assert graph['binding_contract']['observed_columns']==['status']
    assert c.post(url,data=data).status_code==400


def test_occurrence_only_main_and_nested_evidence(tmp_path):
    from test_iaw06_xml_hia_bridge import collection, MANIFEST
    collection(tmp_path, only_tags=True)
    dataset=resolve_xml_relational_dataset(tmp_path,primary_path=MANIFEST)
    assert len(dataset.population('main')['records'])==4
    assert dataset.population('main')['variables']==()
    source,meta=read_source(tmp_path,MANIFEST,'auto')
    assert source.nodes and not source.observations
    assert meta['populations'][0]['records']==4
    assert read_source(tmp_path,MANIFEST,'internal_xml_population:tags')[1]['rows']==6


def test_nested_evidence_retained_without_fake_variables(tmp_path):
    recipe,_=fixture(tmp_path,nested=True)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    d=resolve_xml_relational_dataset(tmp_path,primary_path=relative+'.collection.json')
    main=d.population('main')
    assert main['variables']==('name',)
    assert main['records'][0]['metadata']['nested_occurrences']
    assert 'flag' in main['provenance']['excluded_columns']


def test_child_analysis_publication(tmp_path):
    from ml_lab.artifacts.analysis_publication import publish_analysis, inspect_analysis_publication
    recipe,_=fixture(tmp_path)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    source,meta=read_source(tmp_path,relative+'.collection.json','internal_xml_population:events')
    config={'node_id':EVENT+'/status','variable_id':'status','occurrence_policy':'preserve','min_samples':2}
    report=atomic_node_statistics(source,**config)
    result=publish_analysis(tmp_path,source=source,metadata=meta,configuration=dict(config,source_revision='sha256:'+meta['sha256']),report=report)
    _,doc,lineage=inspect_analysis_publication(tmp_path,result['descriptor']['primary_path'])
    assert lineage=='publication_matches'
    assert doc['source']['revision']=='sha256:'+meta['sha256']


def test_active_context_and_reopen_child(tmp_path):
    from ml_lab.experiments import ExperimentStore, create_workbench_instance, select_workbench_dataset
    from ml_lab.ui.active_logical_dataset import resolve_active_source, save_view, verified_view_selection
    recipe,_=fixture(tmp_path)
    relative='analysis/data/collection.csv'
    materialize_xml_collection(recipe,tmp_path/relative,confirm=True,artifact_project_root=tmp_path)
    store=ExperimentStore(tmp_path)
    ctx=create_workbench_instance(store)
    ctx=select_workbench_dataset(store,ctx['instance_id'],tmp_path/relative,expected_generation=ctx['generation'])
    _,main=resolve_active_source(tmp_path,ctx)
    _,child=read_source(tmp_path,main['path'],'internal_xml_population:events')
    assert child['dataset_digest']==main['dataset_digest']
    pin={k:child[k] for k in ('path','kind','sha256')}
    save_view(store,ctx,'active',pin)
    assert verified_view_selection(ExperimentStore(tmp_path),ctx)==pin
    assert read_source(tmp_path,pin['path'],pin['kind'],pin['sha256'])[1]['rows']==4


def test_external_grandchild_siblings_and_canonical_json(tmp_path):
    from ml_lab.ui.relational_source import read_related_tables
    descriptor,path=related(tmp_path)
    (tmp_path/'events.csv').write_text('id,parent,status\nE1,C1,ok\n')
    (tmp_path/'settings.csv').write_text('id,parent,value\nS1,B,enabled\n')
    descriptor['tables'].extend([
        {'name':'events','path':'events.csv','record_key':'id','parent':{'table':'children','key':'parent'},'variables':['status']},
        {'name':'settings','path':'settings.csv','record_key':'id','parent':{'table':'parents','key':'parent'},'variables':['value']}])
    path.write_text(json.dumps(descriptor))
    d=read_related_tables(tmp_path,descriptor,descriptor_path=path.name,descriptor_sha256='test')
    assert d.population('events')['records'][0]['parent_record_id']=='C1'
    assert d.population('settings')['records'][0]['parent_record_id']=='B'
    (tmp_path/'canonical.json').write_text(d.to_json())
    _,meta=read_source(tmp_path,'canonical.json','related_population:events')
    assert meta['dataset_digest']==d.digest and meta['rows']==1


def test_companion_cannot_be_reinterpreted_as_related_descriptor(tmp_path):
    descriptor,path=related(tmp_path)
    (tmp_path/'parents.csv.collection.json').write_text(json.dumps(descriptor))
    with pytest.raises(StructuredContractError,match='Invalid collection companion'):
        read_source(tmp_path,'parents.csv','auto')
    with pytest.raises(StructuredContractError,match='Use the XML collection manifest'):
        read_source(tmp_path,path.name,'auto')


def test_external_cycle_and_unknown_schema(tmp_path):
    descriptor,path=related(tmp_path)
    descriptor['tables'][0]['parent']={'table':'children','key':'id'}
    path.write_text(json.dumps(descriptor))
    with pytest.raises(ValueError): read_source(tmp_path,path.name,'auto')
    path.write_text(json.dumps({'schema':'ml-lab.related-delimited-tables@99','tables':[]}))
    with pytest.raises(StructuredContractError,match='Unsupported relational source schema'):
        read_source(tmp_path,path.name,'auto')
