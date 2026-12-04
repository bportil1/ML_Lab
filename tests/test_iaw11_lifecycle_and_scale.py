from pathlib import Path
import json
import shutil
import numpy as np
import pytest

from ml_lab.artifacts import inspect_artifact_lifecycle, resolve_internal_artifact
from test_iaw06_xml_hia_bridge import collection, MANIFEST


def test_rebuild_is_deterministic_read_only_and_relocation_is_explicit(tmp_path):
    collection(tmp_path)
    previous = resolve_internal_artifact(tmp_path, primary_path=MANIFEST).descriptor
    def inventory():
        return {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    before = inventory()
    first = inspect_artifact_lifecycle(tmp_path, previous=previous)
    assert first == inspect_artifact_lifecycle(tmp_path, previous=previous)
    assert first['recovery']['status'] == 'unchanged'
    assert inventory() == before
    (tmp_path / 'outputs').mkdir()
    for member in previous.files:
        path = tmp_path / member.path
        path.rename(tmp_path / 'outputs' / path.name)
    moved = inspect_artifact_lifecycle(tmp_path, previous=previous)
    assert moved['recovery']['status'] == 'relocation_candidate'
    assert moved['recovery']['automatic_relink'] is False
    assert all(x['status'] == 'missing' for x in moved['recovery']['original_members'])
    assert moved['recovery']['locations'][0]['eligible']
    # A byte change in any companion invalidates relocation, even with same manifest ID.
    table = tmp_path / 'outputs/xml_collection.csv'
    table.write_bytes(table.read_bytes() + b'\n')
    assert inspect_artifact_lifecycle(tmp_path, previous=previous)['recovery']['status'] == 'unverified'


def test_duplicates_are_never_automatically_selected(tmp_path):
    collection(tmp_path)
    previous = resolve_internal_artifact(tmp_path, primary_path=MANIFEST).descriptor
    (tmp_path / 'outputs').mkdir()
    for member in previous.files:
        path = tmp_path / member.path
        shutil.copyfile(path, tmp_path / 'outputs' / path.name)
    result = inspect_artifact_lifecycle(tmp_path, previous=previous)
    assert result['recovery']['status'] == 'ambiguous'
    assert len(result['duplicates'][0]['locations']) == 2


def test_staging_orphan_and_unknown_schema_are_not_ready(tmp_path):
    directory = tmp_path / 'artifacts/xml_typed_records'; directory.mkdir(parents=True)
    orphan = directory / ('a' * 64 + '.jsonl'); orphan.write_text('{}\n')
    pending = directory / '.typed-crash.tmp'; pending.write_text('partial')
    unknown = directory / ('b' * 64 + '.json'); unknown.write_text('{"schema":"ml-lab.xml-typed-materialization@99"}')
    result = inspect_artifact_lifecycle(tmp_path)['inventory']
    assert not result['artifacts']
    assert {i['status'] for i in result['issues']} == {'incomplete', 'unsupported'}
    assert all(p.is_file() for p in (orphan,pending,unknown))


def test_typed_complete_record_and_subtree_limits_removed(tmp_path):
    from ml_lab.data.xml_ingest import inspect_xml_structure
    from ml_lab.data.xml_typed_representation import build_typed_recipe
    from ml_lab.data.xml_typed_materialize import materialize_typed_xml_records, verify_typed_xml_materialization
    source = tmp_path / 'source.xml'
    source.write_text('<doc>' + '<record><x>1</x></record>' * 5001 + '<record><x>' + '<v/>' * 10001 + '</x></record></doc>')
    recipe = build_typed_recipe(record_root_canonical_path='/doc/record', variables={'/doc/record/x':'object'})
    result = materialize_typed_xml_records(tmp_path / 'project', source, inspect_xml_structure(source), recipe)
    assert result['record_count'] == 5002
    assert verify_typed_xml_materialization(tmp_path / 'project', result['artifact_id'])['complete']


def test_representation_full_input_over_previous_ceilings():
    from ml_lab.representation.sklearn_catalog import explore_representation
    x = np.random.default_rng(1).normal(size=(5001,65))
    report = explore_representation(x, method='pca', components=2)
    assert report['latent_shape'] == [5001,2]
    assert report['scatter']['sampled'] is False
    assert len(report['scatter']['points']) == 5001


def test_profile_defaults_full_rows_and_columns(tmp_path):
    from ml_lab.data.profiling import profile_file
    # Avoid identifier-like columns by using repeated values with varied frequencies.
    path = tmp_path / 'x.csv'
    rng = np.random.default_rng(4)
    rows = rng.integers(0, 7, size=(5001,26))
    np.savetxt(path, rows, fmt='%d', delimiter=',', header=','.join(f'x{i}' for i in range(26)), comments='')
    profile = profile_file(path)
    assert profile.profiled_row_count == profile.relationship_row_count == 5001
    assert len(profile.relationships) == 325
