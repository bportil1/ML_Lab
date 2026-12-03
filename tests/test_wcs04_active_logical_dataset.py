"""WCS-04: active table and verified XML hierarchy share an instance generation."""
import pytest
from ml_lab.experiments import (ExperimentStore, create_workbench_instance,
                                select_workbench_dataset, get_workbench_instance,
                                clear_workbench_dataset, WorkbenchConflict)
from ml_lab.structured import StructuredContractError
from ml_lab.ui.active_logical_dataset import (logical_summary, resolve_active_source,
                                             save_view, load_view, verified_view_selection)
from test_iaw06_xml_hia_bridge import collection, MANIFEST
from test_iaw07_artifact_browser import client


def select(store, context, path):
    return select_workbench_dataset(store, context['instance_id'], path,
                                    expected_generation=context['generation'])


def pin(meta):
    return {key: meta[key] for key in ('path', 'kind', 'sha256')}


def test_verified_collection_main_and_children(tmp_path):
    table = collection(tmp_path, child=True)
    store = ExperimentStore(tmp_path)
    ctx = select(store, create_workbench_instance(store), table)
    assert ctx['active_dataset']['collection_manifest']['path'] == MANIFEST
    logical = logical_summary(tmp_path, ctx)
    assert logical['structural_status'] == 'verified_collection'
    assert logical['population'] == 'main_collection_rows'
    assert logical['child_tables']
    source, meta = resolve_active_source(tmp_path, ctx)
    assert meta['kind'] == 'internal_xml_collection'
    assert meta['path'] == MANIFEST
    assert source.topology['kind'] == 'tree'
    assert len(source.observations) == 4
    assert meta['internal_publication']['child_tables']
    assert meta['internal_publication']['artifact_id'] == logical['artifact_id']
    assert not store.list_runs(ctx['experiment_id'])


def test_manifest_revision_stale_even_if_table_unchanged(tmp_path):
    table = collection(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = select(store, create_workbench_instance(store), table)
    manifest = tmp_path / MANIFEST
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    fresh = get_workbench_instance(store, ctx['instance_id'])
    assert fresh['status'] == 'stale'
    with pytest.raises(StructuredContractError, match='changed'):
        resolve_active_source(tmp_path, fresh)


def test_view_generation_isolation_clear_and_restart(tmp_path):
    a = tmp_path / 'a.csv'; a.write_text('x\n1\n2\n')
    b = tmp_path / 'b.csv'; b.write_text('y\n3\n4\n')
    store = ExperimentStore(tmp_path)
    first = select(store, create_workbench_instance(store), a)
    second = select(store, create_workbench_instance(store), b)
    assert logical_summary(tmp_path, first)['structural_status'] == 'flat_table'
    _, meta = resolve_active_source(tmp_path, first)
    save_view(store, first, 'active', pin(meta))
    assert verified_view_selection(ExperimentStore(tmp_path), first) == pin(meta)
    assert load_view(store, second) is None
    updated = select(store, first, b)
    assert load_view(store, updated) is None
    with pytest.raises(StructuredContractError, match='changed'):
        verified_view_selection(store, updated)
    with pytest.raises(WorkbenchConflict):
        save_view(store, first, 'manual', pin(meta))
    save_view(store, updated, 'cleared', None)
    assert load_view(store, updated)['mode'] == 'cleared'
    cleared = clear_workbench_dataset(store, updated['instance_id'], expected_generation=updated['generation'])
    assert load_view(store, cleared) is None
    assert get_workbench_instance(store, second['instance_id'])['active_dataset']['path'] == 'b.csv'


def test_mounted_switch_and_old_graph_rejection(tmp_path):
    c = client(tmp_path)
    table = collection(tmp_path, child=True)
    root = '/host/ml'
    ctx = c.get(root + '/api/workbench/context').get_json()
    store = ExperimentStore(tmp_path)
    ctx = select(store, ctx, table)
    response = c.get(root + '/workbench/structured')
    assert response.status_code == 200
    assert b'Following active dataset' in response.data
    assert b'Verified internal XML collection' in response.data
    selection = load_view(store, ctx)['selection']
    graph = root + '/workbench/structured/graph'
    old = {'generation': ctx['generation'], 'source_revision': 'sha256:' + selection['sha256']}
    assert c.get(graph, query_string=old).status_code == 200
    other = tmp_path / 'other.csv'; other.write_text('x\n1\n2\n')
    ctx = select(store, ctx, other)
    assert c.get(graph, query_string=old).status_code == 409
    assert c.get(root + '/workbench/structured').status_code == 200
    assert c.get(graph, query_string=old).status_code == 409
    assert load_view(store, ctx)['selection']['path'] == 'other.csv'
    # A stale HTML form must not execute against the new dataset.
    assert c.post(root + '/workbench/structured', data={'section': 'data', 'action': 'structure',
        'view_revision': selection['sha256'], 'view_generation': old['generation']}).status_code == 400


def test_legacy_selection_compatible_but_not_rewritten(tmp_path):
    from ml_lab.experiments.datasets import verify_selection
    table = collection(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = select(store, create_workbench_instance(store), table)
    legacy = dict(ctx['active_dataset'])
    legacy.pop('collection_manifest')
    assert verify_selection(store, legacy) == legacy
    logical = logical_summary(tmp_path, {**ctx, 'active_dataset': legacy})
    assert logical['structural_status'] == 'verified_collection'
    assert logical['manifest_pinned'] is False
    _, meta = resolve_active_source(tmp_path, {**ctx, 'active_dataset': legacy})
    assert meta['kind'] == 'internal_xml_collection'


def test_missing_manifest_does_not_fall_back_to_flat(tmp_path):
    table = collection(tmp_path)
    store = ExperimentStore(tmp_path)
    ctx = select(store, create_workbench_instance(store), table)
    (tmp_path / MANIFEST).unlink()
    assert logical_summary(tmp_path, ctx)['structural_status'] == 'unavailable'
    with pytest.raises(StructuredContractError, match='unavailable'):
        resolve_active_source(tmp_path, ctx)
