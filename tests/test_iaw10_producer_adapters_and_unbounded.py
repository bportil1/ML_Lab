import json
from pathlib import Path
import pytest
from ml_lab import data
from ml_lab.artifacts import discover_internal_artifacts, resolve_internal_artifact
from ml_lab.artifacts.analysis_publication import publish_analysis, inspect_analysis_publication
from ml_lab.artifacts.discovery import _json_document
from test_iaw09_analysis_publication import setup_analysis
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.artifacts.xml_hia_bridge import resolve_xml_collection_hia_bridge


def test_large_report_publication_and_integrity(tmp_path):
    args = setup_analysis(tmp_path)
    args['report']['large_diagnostic'] = 'x' * (16 * 1024 * 1024 + 1)
    published = publish_analysis(tmp_path, **args)
    relative = published['descriptor']['primary_path']
    assert (tmp_path / relative).stat().st_size > 16 * 1024 * 1024
    artifact, doc, _ = inspect_analysis_publication(tmp_path, relative)
    assert artifact.verification.status == 'verified'
    assert doc['report'] == args['report']
    assert resolve_internal_artifact(tmp_path, primary_path=relative).verification.status == 'verified'
    assert publish_analysis(tmp_path, **args) == published


def test_metadata_rejects_duplicate_keys_nonfinite_and_symlinks(tmp_path):
    path = tmp_path / 'x.json'
    for raw in ('{"x":1,"x":2}', '{"x":NaN}', '[1]'):
        path.write_text(raw)
        with pytest.raises(ValueError):
            _json_document(tmp_path, 'x.json')
    path.write_text('{}')
    (tmp_path / 'link.json').symlink_to(path)
    with pytest.raises(ValueError, match='symlink'):
        _json_document(tmp_path, 'link.json')


def test_native_transform_discovery_and_tampering(tmp_path):
    source = tmp_path / 'raw.csv'; source.write_text('id,value\n1,10\n2,20\n')
    target = tmp_path / 'analysis' / 'derived.csv'
    data.apply_transformation(source, {'operations': []}, output=target)
    item = resolve_internal_artifact(tmp_path, primary_path='analysis/derived.csv.manifest.json')
    assert item.descriptor.kind == 'derived_dataset'
    assert item.verification.status == 'verified', item.verification.problems
    assert len(item.descriptor.files) == 4
    assert not item.verification.authoritative_lineage_verified
    target.write_text('id,value\n1,999\n')
    assert resolve_internal_artifact(tmp_path, primary_path='analysis/derived.csv.manifest.json').verification.status == 'changed'


def test_profile_run_checksums_and_legacy(tmp_path):
    raw = tmp_path / 'raw.csv'; raw.write_text('x,y\n1,2\n2,4\n3,6\n')
    manifest = data.persist_profile_run(data.profile_paths([raw], relationship_rows=0),
        output_root=tmp_path / 'analysis/data/profile_runs', run_id='example')
    relative = 'analysis/data/profile_runs/example/manifest.json'
    item = resolve_internal_artifact(tmp_path, primary_path=relative)
    assert item.verification.status == 'verified'
    assert item.descriptor.observation_kind == 'result_only'
    Path(manifest['profiles'][0]['profile_path']).write_text('{}')
    assert resolve_internal_artifact(tmp_path, primary_path=relative).verification.status == 'changed'
    manifest.pop('collection_sha256'); manifest['profiles'][0].pop('profile_sha256')
    (tmp_path / relative).write_text(json.dumps(manifest))
    assert resolve_internal_artifact(tmp_path, primary_path=relative).verification.status == 'incomplete'


@pytest.mark.parametrize('exporter', [materialize_xml_collection, materialize_xml_collection_scaled])
def test_collection_over_previous_per_source_row_limit(tmp_path, exporter):
    inputs = tmp_path / 'input'; inputs.mkdir()
    # A field also exceeds Python's original 128 KiB CSV field ceiling.
    long_value = 'a' * 140000
    for name in ('a', 'b'):
        (inputs / (name+'.xml')).write_text('<records>'+ '<record><value>v</value></record>' * 10000 + '<record><value>'+long_value+'</value></record></records>')
    inv = data.inventory_xml_collection(inputs)
    recipe = build_xml_collection_recipe(inv, data.compare_xml_collection(inv), ['a.xml','b.xml'],
        '/records/record', ['text:/records/record/value'], acknowledge_variants=True, allow_missing_fields=True)
    assert recipe['status'] == 'ready_for_collection_preview'
    target = tmp_path / 'analysis/collection.csv'
    exporter(recipe, target, confirm=True, artifact_project_root=tmp_path)
    result = resolve_xml_collection_hia_bridge(tmp_path, primary_path='analysis/collection.csv.collection.json')
    assert result.status == 'ready'
    assert result.main_row_count == 20002
    assert len(result.binding.rows) == 20002
    assert result.source.observations[-1]['values']['value']['value'] == long_value
