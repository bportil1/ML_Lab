"""IAW-06: XML structure/observations bind only through verified producer evidence."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from ml_lab.artifacts import (
    BRIDGE_SCHEMA, XMLCollectionHIABridgeError,
    resolve_xml_collection_hia_bridge,
)
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_provenance import make_collection_event, provenance_path
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.structured.hierarchical_contracts import HierarchicalScope
from ml_lab.structured.hierarchical_index import inspect_hierarchical_selection
from ml_lab.structured.bindings import source_sha256

MANIFEST = 'analysis/data/xml_collection.csv.collection.json'


def collection(project: Path, *, child=False, scaled=False, explode=False, only_tags=False, namespaced=False, repeated_direct=False):
    inputs = project / 'inputs'
    inputs.mkdir(parents=True)
    for i in range(4):
        tags = '<tag>x</tag><tag>y</tag>' if i < 3 else ''
        if namespaced:
            xml = (f'<r:records xmlns:r="urn:r" xmlns:t="urn:t">'
                   f'<r:record code="{i}"><t:name>N{i}</t:name></r:record></r:records>')
        else:
            quantity = f'<metrics><quantity>{i * 5}</quantity></metrics>' if i != 3 else ''
            xml = (f'<records><record code="{i}"><name>N{i}</name>'
                   f'{quantity}{tags}</record></records>')
        (inputs / f'source{i}.xml').write_text(xml, encoding='utf-8')
    inventory = inventory_xml_collection(inputs)
    names = [f'source{i}.xml' for i in range(4)]
    if namespaced:
        root = '/{urn:r}records/{urn:r}record'
        fields = [f'text:{root}/{{urn:t}}name']
        rules = []
    else:
        root = '/records/record'
        fields = (["text:/records/record/tag"] if only_tags else
                  ['attribute:/records/record@code', 'text:/records/record/name',
                   'text:/records/record/metrics/quantity', 'text:/records/record/tag'])
        strategy = 'explode_rows' if explode else 'separate_table' if child or only_tags else 'join'
        rules = [] if repeated_direct else [{'branch_canonical_path': '/records/record/tag',
                  'strategy': strategy,
                  **({'separate_table_name': 'tags'} if strategy == 'separate_table' else {}),
                  **({'join_delimiter': '|'} if strategy == 'join' else {})}]
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), names, root, fields,
        acknowledge_variants=True, allow_missing_fields=True, rules=rules,
    )
    assert recipe['status'] == 'ready_for_collection_preview'
    table = project / 'analysis/data/xml_collection.csv'
    table.parent.mkdir(parents=True)
    (materialize_xml_collection_scaled if scaled else materialize_xml_collection)(
        recipe, table, confirm=True, artifact_project_root=project,
    )
    return table


def bridge(project: Path, **kwargs):
    return resolve_xml_collection_hia_bridge(project, primary_path=MANIFEST, **kwargs)


def test_four_xml_original_depth_nodes_and_aligned_observations(tmp_path):
    table = collection(tmp_path)
    before = {path.relative_to(tmp_path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in tmp_path.rglob('*') if path.is_file()}
    result = bridge(tmp_path)
    assert result.status == 'ready'
    assert result.structural_status == 'verified_complete'
    assert result.hierarchy.topology == 'tree'
    assert result.hierarchy.level_policy == 'rooted_depth'
    assert result.hierarchy.level_of('/records/record/metrics/quantity') == 3
    assert result.hierarchy.level_of('attribute:/records/record@code') == 2
    assert len(result.source.observations) == 4
    assert result.binding.report['support']['aligned_rows'] == 4
    assert result.source.provenance['row_independence_verified'] is False
    assert any(entry['column'] == 'tag' and entry['reason'] == 'transformed_or_nonatomic_strategy'
               for entry in result.excluded_mappings)  # reduced tag remains excluded
    names = {entry['variable_id']: entry for entry in result.binding.report['variables']}
    assert set(names) == {'@code', 'name', 'metrics/quantity'}
    assert names['metrics/quantity']['node_ids'] == ['/records/record/metrics/quantity']
    assert names['@code']['node_ids'] == ['attribute:/records/record@code']
    assert result.source.observations[3]['values']['metrics/quantity']['status'] == 'missing'
    assert result.source.observations[3]['values']['metrics/quantity']['source_reason'] == 'path_absent'
    assert result.source.observations[0]['values']['metrics/quantity']['value'] == '0'
    assert result.source.observations[0]['source_ref']['__source_file'] == 'source0.xml'
    scope = result.inspect_scope(HierarchicalScope('level', level=3))
    assert scope['mapped_variable_ids'] == ['metrics/quantity']
    assert '/records/record/metrics' in scope['prior_level_node_ids']
    assert scope['statistical_estimates_computed'] is False
    assert result.to_dict()['schema'] == BRIDGE_SCHEMA
    assert result.to_dict()['observation_independence_verified'] is False
    assert 'statistical_estimates_computed' in result.to_dict()
    assert table.is_file()
    after = {path.relative_to(tmp_path): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in tmp_path.rglob('*') if path.is_file()}
    assert before == after  # resolver never rewrites or registers data


def test_node_and_branch_inspection_use_original_ids_and_su05_binding(tmp_path):
    collection(tmp_path)
    result = bridge(tmp_path)
    node = result.inspect_scope(HierarchicalScope('node', ('/records/record/name',)))
    assert node['mapped_variable_ids'] == ['name']
    branch = result.inspect_scope(HierarchicalScope('branch', ('/records/record/metrics',)))
    assert branch['mapped_variable_ids'] == ['metrics/quantity']
    assert branch['node_ids'] == ['/records/record/metrics', '/records/record/metrics/quantity']
    network = result.inspect_scope(HierarchicalScope('network'))
    assert set(network['mapped_variable_ids']) == {'@code', 'name', 'metrics/quantity'}
    assert result.hierarchy.source_digest == source_sha256(result.source)


@pytest.mark.parametrize('scaled', [False, True])
def test_child_tables_are_kept_out_of_main_population(tmp_path, scaled):
    collection(tmp_path, child=True, scaled=scaled)
    result = bridge(tmp_path)
    assert result.status == 'ready'
    assert len(result.child_tables) == 1
    assert result.child_tables[0]['joined_to_main'] is False
    assert result.child_tables[0]['observation_unit'] == 'extracted_child_row'
    assert all(item['column'] != 'tag' for item in result.node_column_mappings)
    assert any(item['reason'] == 'child_population_not_joined'
               for item in result.excluded_mappings)
    assert result.binding.report['support']['independence_verified'] is False


def test_no_atomic_columns_still_preserves_structural_hierarchy(tmp_path):
    collection(tmp_path, only_tags=True)
    result = bridge(tmp_path)
    assert result.status == 'no_atomic_bindings'
    assert result.source is not None and result.hierarchy is not None
    assert result.binding is None
    assert result.to_dict()['aligned_rows'] == 0


def test_structure_only_does_not_load_a_statistical_population(tmp_path):
    collection(tmp_path)
    result = bridge(tmp_path, include_observations=False)
    assert result.status == 'structure_only'
    assert len(result.source.observations) == 0
    assert result.binding is None
    assert result.inspect_scope(HierarchicalScope('level', level=2))['observed_rows_available'] == 0
    with pytest.raises(XMLCollectionHIABridgeError, match='boolean'):
        bridge(tmp_path, include_observations='yes')


def test_removed_original_source_never_produces_guess_depth(tmp_path):
    collection(tmp_path)
    (tmp_path / 'inputs/source3.xml').unlink()
    result = bridge(tmp_path)
    assert result.status == 'topology_unavailable'
    assert result.source is None and result.hierarchy is None
    assert result.main_row_count == 4
    with pytest.raises(XMLCollectionHIABridgeError, match='topology'):
        result.inspect_scope(HierarchicalScope('node', ('/records/record/name',)))


def test_relocated_collection_is_readable_but_hierarchy_not_fabricated(tmp_path):
    original = tmp_path / 'original'
    original.mkdir()
    collection(original)
    relocated = tmp_path / 'relocated'
    shutil.copytree(original / 'analysis', relocated / 'analysis')
    result = bridge(relocated)
    assert result.status == 'topology_unavailable'
    assert result.main_row_count == 4


def test_changed_table_blocks_bridge_before_any_observation_is_read(tmp_path):
    table = collection(tmp_path)
    table.write_bytes(table.read_bytes() + b'bad,row\n')
    with pytest.raises(ValueError, match='integrity failed'):
        bridge(tmp_path)


def test_namespace_canonical_field_identity_survives_graph_projection(tmp_path):
    collection(tmp_path, namespaced=True)
    result = bridge(tmp_path)
    assert result.status == 'ready'
    assert result.hierarchy.level_of('/{urn:r}records/{urn:r}record/{urn:t}name') == 2
    assert result.binding.report['variables'][0]['node_ids'] == ['/{urn:r}records/{urn:r}record/{urn:t}name']


def test_old_manifest_replays_verified_sources_not_header_heuristics(tmp_path):
    table = collection(tmp_path)
    path = Path(str(table) + '.collection.json')
    manifest = json.loads(path.read_text())
    manifest.pop('column_lineage')
    provenance = provenance_path(table)
    manifest['provenance'] = {'status': 'not_recorded'}
    event = make_collection_event(manifest)
    provenance.write_text(json.dumps(event, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    manifest['provenance'] = {
        'status': 'recorded', 'schema': event['schema'], 'path': str(provenance),
        'event_id': event['event_id'],
        'sha256': hashlib.sha256(provenance.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    result = bridge(tmp_path)
    assert result.status == 'ready'
    assert result.mapping_status == 'verified'
    assert {item['column'] for item in result.node_column_mappings} == {'@code', 'name', 'metrics/quantity'}


def test_exploded_rows_are_not_bound_as_independent_samples(tmp_path):
    collection(tmp_path, explode=True)
    result = bridge(tmp_path)
    assert result.status in {'row_shaping_requires_policy', 'repeated_main_records'}
    assert result.binding is None
    assert result.hierarchy is not None
    assert any('exploded main rows' in warning for warning in result.warnings)


def test_source_graph_can_represent_forest_from_explicit_verified_union():
    from ml_lab.artifacts.xml_hia_bridge import _original_union_source
    fake = {
        'nodes': [
            {'id': '/one', 'kind': 'element', 'parent_id': None,
             'source_count': 1, 'total_occurrences': 1, 'missing_source_count': 0},
            {'id': '/two', 'kind': 'element', 'parent_id': None,
             'source_count': 1, 'total_occurrences': 1, 'missing_source_count': 0},
        ],
    }
    source = _original_union_source(fake, 'sha256:' + '0'*64, 'analysis/x.csv', [])
    assert source.topology['kind'] == 'forest'


def test_invalid_comments_or_table_data_refused_even_if_hash_is_recorded(tmp_path, monkeypatch):
    collection(tmp_path)
    from ml_lab.artifacts import xml_hia_bridge as module
    original = module._read_verified_main
    def altered(project, table):
        rows = original(project, table)
        rows[0]['Comments'] = '{bad-json'
        return rows
    monkeypatch.setattr(module, '_read_verified_main', altered)
    with pytest.raises(XMLCollectionHIABridgeError, match='Comments'):
        bridge(tmp_path)


def test_repeated_field_below_record_root_not_auto_bound_even_if_mislabeled(tmp_path, monkeypatch):
    """Defensive check: a misclassified repeated field must not look atomic."""
    from dataclasses import replace
    from ml_lab.artifacts import xml_hia_bridge as module
    collection(tmp_path)
    original = module.resolve_xml_collection_column_mappings

    def misclassified(*args, **kwargs):
        report = original(*args, **kwargs)
        mappings = []
        for item in report.mappings:
            if item['column'] == 'tag':
                item = dict(item, strategy='direct', atomic_direct_binding=True,
                            observation_semantics='extracted_scalar')
            mappings.append(item)
        return replace(report, mappings=tuple(mappings))

    monkeypatch.setattr(module, 'resolve_xml_collection_column_mappings', misclassified)
    result = bridge(tmp_path)
    assert result.status == 'ready'  # other main direct columns remain eligible
    assert all(entry['column'] != 'tag' for entry in result.node_column_mappings)
    assert any(entry['column'] == 'tag' and
               entry['reason'] == 'repeated_source_node_requires_occurrence_policy'
               for entry in result.excluded_mappings)


def test_namespace_or_literal_null_token_does_not_change_observed_value(tmp_path):
    from ml_lab.data.xml_null_export import decode_value
    assert decode_value(r'\\N') == r'\N'
    collection(tmp_path, namespaced=True)
    result = bridge(tmp_path)
    assert result.status == 'ready'
    assert result.source.observations[0]['values']['t:name']['value'] == 'N0'


def test_large_verified_union_is_indexed_without_graph_display_cutoffs():
    from ml_lab.artifacts.xml_hia_bridge import _original_union_source
    union = {'nodes': [{
        'id': '/records' if i == 0 else f'/records/item{i}',
        'kind': 'element',
        'parent_id': None if i == 0 else '/records',
        'source_count': 1, 'total_occurrences': 1, 'missing_source_count': 0,
    } for i in range(5101)]}
    source = _original_union_source(union, 'sha256:' + 'a' * 64, 'analysis/t.csv', [])
    from ml_lab.structured.hierarchical_index import build_hierarchy_index
    index = build_hierarchy_index(source)
    assert index.node_count == 5101
    assert index.edge_count == 5100
    assert len(index.level_ids(1)) == 5100


def test_existing_hia_level_estimator_consumes_verified_main_observation_cells(tmp_path):
    """IAW-06's emitted source is usable by HIA-07 without reimport or header guessing."""
    from ml_lab.structured.hierarchical_level_statistics import analyze_hierarchical_level
    collection(tmp_path)
    view = bridge(tmp_path)
    report = analyze_hierarchical_level(
        view.source, level=2,
        mappings=[
            {'node_id': '/records/record/name', 'variable_id': 'name'},
            {'node_id': 'attribute:/records/record@code', 'variable_id': '@code'},
        ], min_samples=2,
    )
    assert report['level_information']['status'] == 'ok'
    assert report['level_information']['support'] == 4
    assert report['level_information']['total_correlation_bits'] == pytest.approx(2.0)
    assert report['level_information']['finite_sample_bias_warning'] is True
    assert report['source_digest'] == source_sha256(view.source)
