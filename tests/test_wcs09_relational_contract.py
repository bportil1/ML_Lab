"""WCS-09: independent populations, exact mappings and explicit coverage."""
from copy import deepcopy
import json

import pytest

from ml_lab.structured import (CONTRACT_SCHEMA, RELATIONAL_SCHEMA, HierarchicalDataset,
    StructuredObject, StructuredContractError, VariableBinding, bind_observations)
from ml_lab.structured.bindings import source_sha256


def topology(kind='tree'):
    return {'schema': CONTRACT_SCHEMA, 'topology': {'kind': kind},
            'nodes': [{'id': n, 'kind': 'field', 'attributes': {}} for n in ['P', 'C', 'G', 'S']],
            'edges': [{'id': f'e{i}', 'kind': 'contains', 'source_id': a, 'target_id': b}
                      for i, (a,b) in enumerate([('P','C'), ('C','G'), ('P','S')])],
            'observations': [], 'observation_unit': 'record', 'provenance': {'adapter': 'test'}}


def row(id, parent, value):
    return {'observation_id': id, 'parent_record_id': parent, 'values': {'x': value}}


def cell(v):
    return {'status': 'present', 'value': v}


def pop(id, anchor, rows, parent=None, coverage='complete', overrides=None):
    return {'population_id': id, 'anchor_node_id': anchor, 'observation_unit': 'record',
            'variables': ['x'], 'bindings': [{'variable_id': 'x', 'node_ids': [anchor]}],
            'parent': None if parent is None else {'population_id': parent, 'min_children': 0, 'max_children': None},
            'coverage': {'default': coverage, 'by_parent': overrides or {}},
            'records': rows, 'provenance': {'member': id + '.csv'}}


def fixture():
    return {'schema': RELATIONAL_SCHEMA, 'structure': topology(), 'provenance': {'origin':'declared'},
            'populations': [pop('parents','P',[row('a',None,cell('A')),row('b',None,cell('B')),
                       row('c',None,cell('C')),row('d',None,cell('D'))]),
                pop('children','C',[row('a','a',cell(1)),row('b','a',{'status':'missing','value':None,'source_reason':'path_absent'})],
                    'parents', overrides={'c':'unknown','d':'missing'}),
                pop('grandchildren','G',[row('g1','a',{'status':'empty','value':''}),
                    row('g2','b',{'status':'explicit_null','value':None,'source_reason':'xsi_nil'})],'children'),
                pop('siblings','S',[row('s1','a',cell(3)),row('s2','a',cell(4)),row('s3','a',cell(5))],'parents')]}


def test_complete_roundtrip_and_scoped_record_id():
    raw = fixture(); dataset = HierarchicalDataset.from_dict(raw)
    copy = HierarchicalDataset.from_json(dataset.to_json())
    assert copy.to_dict() == dataset.to_dict()
    assert copy.digest == dataset.digest
    assert [len(p['records']) for p in dataset.populations] == [4,2,2,3]
    assert not dataset.structure.observations
    raw['populations'][0]['records'][0]['values']['x']['value'] = 'mutated'
    assert dataset.populations[0]['records'][0]['values']['x']['value'] == 'A'
    with pytest.raises(TypeError):
        dataset.populations[0]['records'][0]['values']['x']['value'] = 'mutated'
    with pytest.raises(StructuredContractError, match='projection'):
        dataset.to_structured_object()


def test_zero_unknown_missing_and_partial_support():
    d = HierarchicalDataset.from_dict(fixture())
    assert d.child_support('children','a') == {'coverage':'complete','observed_count':2,'exact_count':2}
    assert d.child_support('children','b') == {'coverage':'complete','observed_count':0,'exact_count':0}
    assert d.child_support('children','c') == {'coverage':'unknown','observed_count':0,'exact_count':None}
    assert d.child_support('children','d') == {'coverage':'missing','observed_count':0,'exact_count':None}
    raw = fixture(); raw['populations'][1]['coverage']['by_parent']['a'] = 'unknown'
    assert HierarchicalDataset.from_dict(raw).child_support('children','a')['exact_count'] is None


def test_existing_binding_engine_uses_only_selected_population():
    d = HierarchicalDataset.from_dict(fixture())
    source = d.population_source('children')
    result = bind_observations(source, d.binding_plan('children'))
    assert len(result.rows) == 2
    assert result.rows[1]['values']['x']['source_reason'] == 'path_absent'
    assert source.observations[0]['metadata']['relational_record_ref']['parent_record_id'] == 'a'
    assert source.provenance['relational_projection']['row_independence_verified'] is False
    with pytest.raises(StructuredContractError, match='fingerprint'):
        bind_observations(d.population_source('grandchildren'), d.binding_plan('children'))
    assert d.population_source('grandchildren').observations[0]['values']['x']['status'] == 'empty'
    assert d.population_source('grandchildren').observations[1]['values']['x']['status'] == 'explicit_null'


@pytest.mark.parametrize('mutation,match', [
    (lambda x:x['populations'].append(deepcopy(x['populations'][0])), 'duplicate population'),
    (lambda x:x['populations'][1]['records'].append(deepcopy(x['populations'][1]['records'][0])), 'duplicate record'),
    (lambda x:x['populations'][1]['records'][0].update(parent_record_id='absent'), 'dangling'),
    (lambda x:x['populations'][1]['records'][0].update(parent_record_id=['a','b']), 'nonempty string'),
    (lambda x:x['populations'][1]['parent'].update(population_id='absent'), 'unknown parent population'),
    (lambda x:x['populations'][1]['bindings'][0].update(node_ids=['absent']), 'unknown structural node'),
    (lambda x:x['populations'][1]['bindings'][0].update(variable_id='absent'), 'unknown or duplicate bound'),
    (lambda x:x['populations'][1]['bindings'].append(deepcopy(x['populations'][1]['bindings'][0])), 'duplicate bound'),
    (lambda x:x['populations'][1]['records'][0]['values'].clear(), 'exactly the declared variables'),
    (lambda x:x['populations'][1]['coverage']['by_parent'].update(a='missing'), 'conflicts'),
    (lambda x:x['populations'][1]['coverage']['by_parent'].update(absent='complete'), 'unknown parent record'),
    (lambda x:x['populations'][1]['parent'].update(max_children=1), 'maximum'),
    (lambda x:x['populations'][1]['parent'].update(min_children=1), 'minimum'),
    (lambda x:x['populations'][0]['records'][0].update(parent_record_id='a'), 'root record'),
    (lambda x:x['populations'][1]['records'][0]['values']['x'].update(status='missing'), 'null state'),
])
def test_reject_invalid_evidence(mutation, match):
    raw = fixture(); mutation(raw)
    with pytest.raises(StructuredContractError, match=match):
        HierarchicalDataset.from_dict(raw)


def test_population_cycles_rejected_even_when_no_records():
    raw = fixture(); raw['populations'] = [pop('a','P',[],'b'),pop('b','C',[],'a')]
    with pytest.raises(StructuredContractError, match='cycle'):
        HierarchicalDataset.from_dict(raw)


@pytest.mark.parametrize('kind', ['tree','forest','dag','directed_graph','undirected_graph'])
def test_original_topology_is_not_inferred_or_replaced(kind):
    raw = fixture(); raw['structure'] = topology(kind)
    if kind == 'forest': raw['structure']['edges'].pop()
    if kind == 'directed_graph': raw['structure']['edges'].append({'id':'cycle','kind':'link','source_id':'G','target_id':'P'})
    d = HierarchicalDataset.from_dict(raw)
    assert d.structure.topology['kind'] == kind
    assert len(d.structure.edges) == len(raw['structure']['edges'])


@pytest.mark.parametrize('empty', [True,False])
def test_legacy_roundtrip_keeps_original_identity_and_missingness(empty):
    source = topology(); source['object_id'] = 'external-original-id'
    if not empty:
        source['observations'] = [{'observation_id':'r1','values':{'x':{'status':'multiple','value':None,'occurrences':[
            {'status':'empty','value':''},{'status':'unknown','value':None,'source_reason':'unresolved'}]}}, 'lineage':{'origin':'sample'}}]
    original = StructuredObject.from_dict(source)
    migrated = HierarchicalDataset.from_structured_object(original, bindings=() if empty else (VariableBinding('x',('C',)),))
    reopened = HierarchicalDataset.from_json(migrated.to_json())
    assert reopened.to_structured_object().to_dict() == original.to_dict()
    assert reopened.populations[0]['provenance']['source_digest'] == source_sha256(original)
    if not empty:
        changed = reopened.to_dict(); changed['populations'][0]['records'][0]['values']['x']['occurrences'][0] = cell(42)
        with pytest.raises(StructuredContractError, match='fingerprint mismatch'):
            HierarchicalDataset.from_dict(changed)


def test_arbitrary_depth_population_links_and_occurrence_only_rows():
    raw = {'schema':RELATIONAL_SCHEMA,'structure':topology(),'provenance':{},'populations':[]}
    for i in range(1201):
        p = pop(str(i),'P',[row('r',None if i == 0 else 'r',cell(i))],None if i == 0 else str(i-1))
        p['variables'] = []; p['bindings'] = []; p['records'][0]['values'] = {}
        raw['populations'].append(p)
    d = HierarchicalDataset.from_json(HierarchicalDataset.from_dict(raw).to_json())
    assert len(d.populations) == 1201
    assert d.child_support('1200','r')['exact_count'] == 1
    with pytest.raises(StructuredContractError,match='occurrence-only'):
        d.population_source('1200')


def test_duplicate_json_key_rejected():
    with pytest.raises(StructuredContractError, match='duplicate JSON field'):
        HierarchicalDataset.from_json('{"schema":"a","schema":"b"}')


def test_deep_metadata_and_cyclic_json():
    raw = fixture()
    nested = {'leaf': True}
    for _ in range(150):
        nested = {'nested': nested}
    raw['provenance']['nested'] = nested
    d = HierarchicalDataset.from_dict(raw)
    assert HierarchicalDataset.from_json(d.to_json()).digest == d.digest
    raw['provenance']['cycle'] = raw['provenance']
    with pytest.raises(StructuredContractError, match='cyclic JSON'):
        HierarchicalDataset.from_dict(raw)


def test_wcs08_header_adapter_migrates_without_changing_observations(tmp_path):
    from ml_lab.ui.structured_workbench import read_source
    file = tmp_path / 'paths.csv'
    file.write_text('/root/child/x,/root/y\n1,a\n2,b\n')
    source, meta = read_source(tmp_path, file.name, 'auto')
    bindings = tuple(VariableBinding(m['variable_id'], (m['node_id'],))
                     for m in meta['verified_mappings'])
    logical = HierarchicalDataset.from_structured_object(source, bindings=bindings)
    assert logical.to_structured_object().to_json() == source.to_json()
    assert len(bind_observations(logical.population_source('legacy'), logical.binding_plan('legacy')).rows) == 2


def test_iaw06_bridge_migrates_verified_main_without_inventing_child_rows(tmp_path):
    from test_iaw06_xml_hia_bridge import collection, bridge
    collection(tmp_path, child=True)
    original = bridge(tmp_path)
    assert original.status == 'ready'
    logical = HierarchicalDataset.from_structured_object(original.source, bindings=original.binding_plan.variables)
    assert logical.to_structured_object().to_json() == original.source.to_json()
    assert len(logical.populations) == 1
    assert logical.populations[0]['coverage']['default'] == 'unknown'
    assert original.child_tables  # Migration does not manufacture their observations.
