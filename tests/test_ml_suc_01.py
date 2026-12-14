"""Exact project publication selection, independent of inventory placement."""
import json
import shutil
from pathlib import Path

import pytest

from ml_lab.artifacts import (ArtifactDiscoveryError, discover_internal_artifacts,
                              resolve_internal_artifact)
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.structured import StructuredContractError, source_sha256
from ml_lab.ui.internal_artifact_selection import read_internal_xml
from ml_lab.ui.structured_workbench import read_source
from ml_lab.ui.active_logical_dataset import resolve_active_source
from ml_lab.experiments import (ExperimentStore, create_workbench_instance,
                                select_workbench_dataset)
from test_ml_col_06 import publish
from test_data_matrix_05f import fixture, request as matrix_request, register_owned_matrix


def custom_collection(root):
    manifest, _, _ = publish(root, materialize_xml_collection, 'csv')
    recipe = json.loads(manifest.read_bytes())['recipe']
    table = root / 'custom' / 'publication.csv'
    materialize_xml_collection(recipe, table, confirm=True, artifact_project_root=root)
    return table, table.with_suffix('.csv.collection.json')


def test_exact_collection_outside_inventory_and_active_handoff(tmp_path):
    table, manifest = custom_collection(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    assert relative not in {a.descriptor.primary_path for a in discover_internal_artifacts(tmp_path).artifacts}
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    artifact = resolve_internal_artifact(tmp_path, primary_path=relative)
    assert artifact.verification.status == 'verified'
    source, meta = read_source(tmp_path, relative, 'auto')
    assert meta['path'] == relative and meta['internal_publication']['artifact_id'] == artifact.descriptor.artifact_id
    assert len(meta['populations']) == 3 and meta['rows'] == 2
    reopened, _ = read_source(tmp_path, relative, meta['kind'], meta['sha256'])
    assert source_sha256(source) == source_sha256(reopened)
    direct, direct_meta = read_source(tmp_path, table.relative_to(tmp_path).as_posix(), 'auto')
    assert source_sha256(direct) == source_sha256(source) and direct_meta == meta
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    ctx = select_workbench_dataset(store, ctx['instance_id'], table, expected_generation=ctx['generation'])
    _, active = resolve_active_source(tmp_path, ctx)
    assert active == meta
    child = next(p for p in meta['populations'] if p['parent'] is not None)
    _, child_meta = read_source(tmp_path, relative, 'internal_xml_population:' + child['id'])
    assert child_meta['rows'] == child['records']
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='changed'):
        read_source(tmp_path, relative, meta['kind'], meta['sha256'])


def test_exact_path_not_replaced_by_ambiguous_id(tmp_path):
    manifest, _, _ = publish(tmp_path, materialize_xml_collection, 'csv')
    relative = manifest.relative_to(tmp_path).as_posix()
    item = resolve_internal_artifact(tmp_path, primary_path=relative)
    other = tmp_path / 'outputs' / manifest.name
    other.parent.mkdir()
    shutil.copyfile(manifest, other)
    with pytest.raises(ArtifactDiscoveryError, match='ambiguous'):
        resolve_internal_artifact(tmp_path, artifact_id=item.descriptor.artifact_id)
    source, meta = read_internal_xml(tmp_path, relative, artifact_id=item.descriptor.artifact_id)
    assert len(source.observations) == 2 and len(meta['populations']) == 3
    with pytest.raises(ValueError):
        read_internal_xml(tmp_path, other.relative_to(tmp_path).as_posix())


def test_exact_path_still_rejects_unsafe_or_invalid_publications(tmp_path):
    _, manifest = custom_collection(tmp_path)
    alias = tmp_path / 'alias'
    alias.symlink_to(manifest.parent, target_is_directory=True)
    for path in ('alias/' + manifest.name, '../' + manifest.name, str(manifest)):
        with pytest.raises(ValueError):
            resolve_internal_artifact(tmp_path, primary_path=path)
    manifest.write_text('{bad json')
    with pytest.raises(ValueError):
        read_source(tmp_path, manifest.relative_to(tmp_path).as_posix(), 'auto')


def test_matrix_selection_pins_lineage_and_companion(tmp_path):
    source = fixture(tmp_path)
    saved = Path(register_owned_matrix(source, matrix_request(source), project_root=tmp_path)['path'])
    relative = saved.relative_to(tmp_path).as_posix()
    obj, meta = read_source(tmp_path, relative + '.matrix.json', 'auto')
    assert meta['path'] == relative and meta['matrix_provenance_sha256']
    assert len(obj.observations) == 101
    store = ExperimentStore(tmp_path)
    ctx = create_workbench_instance(store)
    ctx = select_workbench_dataset(store, ctx['instance_id'], saved, expected_generation=ctx['generation'])
    _, active = resolve_active_source(tmp_path, ctx)
    assert active == meta
    lineage = Path(str(saved) + '.provenance.json')
    lineage.write_bytes(lineage.read_bytes() + b'\n')
    with pytest.raises(StructuredContractError, match='changed'):
        read_source(tmp_path, relative, meta['kind'], meta['sha256'])
    _, new = read_source(tmp_path, relative, 'auto')
    assert new['sha256'] != meta['sha256']
    with pytest.raises(StructuredContractError, match='changed'):
        resolve_active_source(tmp_path, ctx)
    companion = Path(str(saved) + '.matrix.json')
    # A portable copy can have a new manifest without a recorded event; a stale
    # active context must still not accept a changed companion.
    lineage.unlink()
    companion.write_bytes(companion.read_bytes() + b'\n')
    with pytest.raises(StructuredContractError, match='changed'):
        resolve_active_source(tmp_path, ctx)


def test_mounted_exact_path_inspection(tmp_path):
    from test_iaw07_artifact_browser import client
    _, manifest = custom_collection(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    c = client(tmp_path)
    url = '/host/ml/workbench/artifacts'
    response = c.get(url, query_string={'lookup':'collection', 'primary_path':relative})
    assert response.status_code == 200
    assert b'Open in Structural Uncertainty' in response.data
    identity = resolve_internal_artifact(tmp_path, primary_path=relative).descriptor.artifact_id
    result = c.post('/host/ml/workbench/structured', data={'section':'data','action':'select_internal',
                    'path':relative,'artifact_id':identity})
    assert result.status_code == 200
    assert b'Verified internal XML collection' in result.data
