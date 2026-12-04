"""WCS-08: deterministic topology and exact bindings, not inferred occurrences."""
import csv
import pytest
from ml_lab.structured import StructuredContractError
from ml_lab.ui.structured_workbench import read_source
from ml_lab.ui.structured_graph_view import make_shared_graph_payload
from ml_lab.ui.internal_artifact_selection import enforce_verified_mappings
from ml_lab.ui.active_logical_dataset import resolve_active_source
from ml_lab.experiments import ExperimentStore, create_workbench_instance, select_workbench_dataset
from test_iaw06_xml_hia_bridge import collection, MANIFEST


def table(root, headers, rows, name='path.csv'):
    p = root / name
    with p.open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, delimiter='\t' if name.endswith('.tsv') else ',')
        writer.writerow(headers)
        writer.writerows(rows)
    return p


def test_absolute_paths_bind_actual_columns_and_prefix_variable(tmp_path):
    headers = ['/level1/level2', '/level1/level2/quantity', '/level1/level3/status', 'literal.name']
    p = table(tmp_path, headers, [['x','001','yes','a'],['y','','no','b']])
    obj, meta = read_source(tmp_path, p.name, 'auto')
    assert meta['detected_adapter'] == 'header_hierarchy'
    assert meta['header_policy'] == 'absolute_slash'
    assert len(meta['verified_mappings']) == 4
    bindings = {m['variable_id']:m['node_id'] for m in meta['verified_mappings']}
    assert any(e['source_id'] == bindings[headers[0]] and e['target_id'] == bindings[headers[1]] for e in obj.edges)
    assert obj.observations[0]['values'][headers[1]]['value'] == '001'
    assert obj.observations[1]['values'][headers[1]]['status'] == 'empty'
    payload = make_shared_graph_payload(obj, fingerprint=meta['sha256'])
    groups = {n['id']:n['group'] for n in payload['view']['nodes']}
    assert groups[bindings[headers[1]]] == 'depth-03'
    assert payload['view']['title'] == 'Header-encoded hierarchy'
    assert not any('occurrence_count' in n['attributes'] for n in obj.nodes)
    assert read_source(tmp_path, p.name, 'auto', meta['sha256'])[0].object_id == obj.object_id
    with pytest.raises(StructuredContractError, match='binding'):
        enforce_verified_mappings(meta, {'node_id':bindings[headers[0]],'variable_id':headers[1]})
    enforce_verified_mappings(meta, {'node_id':bindings[headers[1]],'variable_id':headers[1]})
    p.write_text(p.read_text()+'z,2,yes,c\n')
    with pytest.raises(StructuredContractError, match='changed'):
        read_source(tmp_path, p.name, 'auto', meta['sha256'])


@pytest.mark.parametrize('sep,headers', [('.', ['root.a.x','root.a.y']), ('::',['root::a::x','root::a::y']), ('|',['root|a|x','root|a|y'])])
def test_ambiguous_conventions_opt_in_and_revision(tmp_path, sep, headers):
    p = table(tmp_path, headers, [['1','2']], 'data.tsv')
    flat, a = read_source(tmp_path, p.name, 'auto')
    hierarchy, b = read_source(tmp_path, p.name, 'paths:'+sep)
    assert a['detected_adapter'] == 'tabular'
    assert b['detected_adapter'] == 'header_hierarchy'
    assert len(hierarchy.nodes) > len(flat.nodes)
    assert b['sha256'] != a['sha256']
    with pytest.raises(StructuredContractError, match='changed'):
        read_source(tmp_path, p.name, 'tabular', b['sha256'])


def test_namespace_attribute_escapes_and_collision(tmp_path):
    p = table(tmp_path, ['/{https://example.org/ns}root/@{https://example.org/ns}id', r'/root/a\/b','/root/a/b'], [['1','2','3']])
    obj, meta = read_source(tmp_path, p.name, 'auto')
    paths = [list(n['attributes']['path_segments']) for n in obj.nodes if 'path_segments' in n['attributes']]
    assert ['{https://example.org/ns}root','@{https://example.org/ns}id'] in paths
    assert ['root','a/b'] in paths and ['root','a','b'] in paths
    assert len({m['node_id'] for m in meta['verified_mappings']}) == 3
    p = table(tmp_path, ['/root/x','root/x'], [['1','2']])
    with pytest.raises(StructuredContractError, match='same path'):
        read_source(tmp_path, p.name, 'paths:/')
    p = table(tmp_path, ['/root//x'], [['1']])
    with pytest.raises(StructuredContractError, match='empty path'):
        read_source(tmp_path, p.name, 'auto')
    assert read_source(tmp_path,p.name,'tabular')[1]['detected_adapter'] == 'tabular'


def test_collection_companion_wins_and_tamper_rejected(tmp_path):
    p = collection(tmp_path, child=True)
    obj, meta = read_source(tmp_path,p.relative_to(tmp_path).as_posix(),'auto')
    assert meta['kind'] == 'internal_xml_collection'
    assert meta['path'] == MANIFEST
    same, _ = read_source(tmp_path, MANIFEST, 'auto')
    assert same.object_id == obj.object_id
    p.write_text(p.read_text()+'bad\n')
    with pytest.raises(StructuredContractError, match='verified|Verified'):
        read_source(tmp_path, p.relative_to(tmp_path).as_posix(), 'auto')


def test_active_dataset_uses_header_hierarchy(tmp_path):
    p = table(tmp_path, ['/root/a/x','/root/a/y'], [['1','2'],['2','3']])
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    ctx = select_workbench_dataset(store,ctx['instance_id'],p,expected_generation=ctx['generation'])
    obj, meta = resolve_active_source(tmp_path,ctx)
    assert meta['detected_adapter'] == 'header_hierarchy'
    assert meta['source_file_sha256'] == ctx['active_dataset']['sha256']
    assert read_source(tmp_path,meta['path'],meta['kind'],meta['sha256'])[0].object_id == obj.object_id


def test_bad_companion_cannot_become_generic_json(tmp_path):
    p = table(tmp_path, ['/a/b'], [['x']])
    p.with_name(p.name+'.collection.json').write_text('{"not":"a collection"}')
    with pytest.raises(StructuredContractError, match='companion'):
        read_source(tmp_path,p.name,'auto')


def test_header_hierarchy_has_no_fixed_depth_or_column_ceiling(tmp_path):
    path = '/' + '/'.join('d'+str(i) for i in range(150))
    headers = [path+'/'+str(i) for i in range(1001)]
    p = table(tmp_path, headers, [['v']*len(headers)])
    obj, meta = read_source(tmp_path,p.name,'auto')
    assert len(meta['verified_mappings']) == 1001
    assert len(obj.nodes) == 1152


def test_existing_hia_estimator_uses_bound_header_leaf(tmp_path):
    p = table(tmp_path, ['/root/a/x','/root/a/y'], [['a','b'],['b','b'],['a','a'],['b','a']])
    obj, meta = read_source(tmp_path, p.name, 'auto')
    from ml_lab.structured import analyze_hierarchical_level
    result = analyze_hierarchical_level(obj, level=3, mappings=meta['verified_mappings'], min_samples=2)
    assert result['level_information']['support'] == 4
    assert result['level_information']['status'] == 'ok'
    assert result['level_information']['total_correlation_bits'] == pytest.approx(0)


def test_mounted_auto_and_custom_reopen(tmp_path):
    from test_iaw07_artifact_browser import client
    c = client(tmp_path)
    p = table(tmp_path, ['root.a.x','root.a.y'], [['a','b'],['b','a']])
    url = '/host/ml/workbench/structured'
    assert c.post(url, data={'section':'data','action':'select','path':p.name,'kind':'auto'}).status_code == 200
    result = c.post(url, data={'section':'data','action':'select','path':p.name,'kind':'custom_paths','path_separator':'.'})
    assert result.status_code == 200
    assert b'Detected header hierarchy' in result.data
    graph = c.get(url+'/graph').get_json()
    assert graph['binding_contract']['mapping_origin'] == 'exact_header_binding'
    assert len(graph['binding_contract']['verified_mappings']) == 2
    assert graph['view']['title'] == 'Header-encoded hierarchy'
