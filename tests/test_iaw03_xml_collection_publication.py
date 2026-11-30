"""IAW-03: XML-C5/C6/C7 publications are discoverable, but checkpoints are not."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_lab.artifacts import (
    PUBLICATION_SCHEMA, discover_internal_artifacts, inspect_xml_collection_publication,
    publication_receipt_after_commit,
)
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_provenance import (
    checkpoint_path, provenance_path, regenerate_xml_collection,
    resume_xml_collection_export, start_checkpoint,
)
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import (
    inspect_xml_collection_scaled, materialize_xml_collection_scaled,
)
from ml_lab.data.xml_similarity import compare_xml_collection


def recipe_for(project: Path, *, child=False):
    source_root = project / 'input_xml'
    source_root.mkdir(parents=True)
    (source_root / 'one.xml').write_text(
        '<rows><item><name>A</name><tag>x</tag><tag>y</tag></item></rows>')
    (source_root / 'two.xml').write_text(
        '<rows><item><name>B</name></item></rows>')
    inventory = inventory_xml_collection(source_root)
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), ['one.xml', 'two.xml'],
        '/rows/item', ['text:/rows/item/name', 'text:/rows/item/tag'],
        allow_missing_fields=True, acknowledge_variants=True,
        rules=[{'branch_canonical_path': '/rows/item/tag',
                'strategy': 'separate_table' if child else 'join',
                'separate_table_name': 'tags' if child else '', 'join_delimiter': '|'}],
    )
    assert recipe['status'] == 'ready_for_collection_preview'
    return recipe


def output_for(project: Path, name='collection.csv') -> Path:
    target = project / 'analysis' / 'data' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def test_c5_returns_verified_receipt_with_stable_identity_and_unchanged_manifest(tmp_path):
    recipe = recipe_for(tmp_path, child=True)
    target = output_for(tmp_path)
    result = materialize_xml_collection(
        recipe, target, confirm=True, artifact_project_root=tmp_path)
    receipt = result['artifact_publication']
    assert receipt['schema'] == PUBLICATION_SCHEMA
    assert receipt['status'] == receipt['verification_status'] == 'verified'
    assert receipt['authoritative_lineage_verified'] is True
    assert receipt['primary_path'] == 'analysis/data/collection.csv.collection.json'
    assert [Path(p).name for p in receipt['member_paths']] == [
        'collection.csv.collection.json', 'collection.csv', 'collection__tags.csv',
        'collection.csv.provenance.json',
    ]
    assert receipt == inspect_xml_collection_publication(tmp_path, target)
    discovered = [x for x in discover_internal_artifacts(tmp_path).artifacts
                  if x.descriptor.kind == 'xml_collection']
    assert len(discovered) == 1
    assert receipt['artifact_id'] == discovered[0].descriptor.artifact_id
    persisted = json.loads(Path(str(target) + '.collection.json').read_text())
    assert 'artifact_publication' not in persisted  # receipt never changes signed files
    assert 'artifact_publication' not in json.loads(provenance_path(target).read_text())
    assert not checkpoint_path(target).exists()
    assert not (tmp_path / 'analysis/ml_lab/experiments.sqlite3').exists()


def test_c5_without_explicit_project_root_remains_backwards_compatible(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    manifest = materialize_xml_collection(recipe, target, confirm=True)
    assert 'artifact_publication' not in manifest
    assert manifest == json.loads(Path(str(target) + '.collection.json').read_text())
    assert inspect_xml_collection_publication(tmp_path, target)['status'] == 'verified'


def test_scaled_c7_returns_same_kind_and_keeps_checkpoint_recovery_outside_catalog(tmp_path):
    recipe = recipe_for(tmp_path, child=True)
    target = output_for(tmp_path, 'scaled.tsv')
    result = materialize_xml_collection_scaled(
        recipe, target, confirm=True, artifact_project_root=tmp_path)
    receipt = result['artifact_publication']
    assert receipt['status'] == receipt['verification_status'] == 'verified'
    assert receipt['authoritative_lineage_verified']
    assert [p for p in receipt['member_paths'] if '__tags' in p]
    assert inspect_xml_collection_scaled(target)['status'] == 'no_checkpoint'
    persisted = json.loads(Path(str(target) + '.collection.json').read_text())
    assert persisted['execution']['mode'] == 'c7_per_source_checkpointed'
    assert 'artifact_publication' not in persisted


def test_checkpoint_only_is_not_published_or_discovered(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    start_checkpoint(recipe, target)
    status = inspect_xml_collection_publication(tmp_path, target)
    assert status['status'] == 'unpublished'
    assert status['artifact_id'] is None
    assert status['checkpoints']['c5'] == 'present_non_authoritative'
    assert not discover_internal_artifacts(tmp_path).artifacts
    assert not (tmp_path / 'analysis/ml_lab/experiments.sqlite3').exists()


def test_c6_resume_and_regeneration_expose_receipt_without_modifying_provenance(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    start_checkpoint(recipe, target)
    replay = resume_xml_collection_export(
        target, confirm=True, artifact_project_root=tmp_path)
    assert replay['artifact_publication']['status'] == 'verified'
    second = output_for(tmp_path, 'regenerated.csv')
    regeneration = regenerate_xml_collection(
        provenance_path(target), second, confirm=True, artifact_project_root=tmp_path)
    assert regeneration['status'] == 'verified_reproduction'
    assert regeneration['new_manifest']['artifact_publication']['status'] == 'verified'
    assert regeneration['new_manifest']['artifact_publication']['artifact_id']
    assert 'artifact_publication' not in json.loads(Path(str(second) + '.collection.json').read_text())


def test_changed_main_table_is_reviewable_and_never_issued_a_verified_receipt(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    materialize_xml_collection(recipe, target, confirm=True, artifact_project_root=tmp_path)
    target.write_text(target.read_text().replace('A', 'Tampered'))
    receipt = inspect_xml_collection_publication(tmp_path, target)
    assert receipt['status'] == 'needs_review'
    assert receipt['verification_status'] == 'changed'
    assert receipt['authoritative_lineage_verified'] is False
    assert receipt['artifact_id'] is not None


def test_symlinked_table_is_never_followed(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    materialize_xml_collection(recipe, target, confirm=True)
    outside = tmp_path.parent / f'{tmp_path.name}-external.csv'
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    try:
        state = inspect_xml_collection_publication(tmp_path, target)
        assert state['status'] == 'unsafe'
        assert state['artifact_id'] is None
    finally:
        target.unlink()
        outside.unlink()


def test_output_outside_project_is_not_registered_as_project_generated(tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    other = tmp_path / 'other.csv'
    state = inspect_xml_collection_publication(project, other)
    assert state['status'] == 'not_project_local'
    assert state['artifact_id'] is None
    nonstandard = project / 'scratch.csv'
    assert inspect_xml_collection_publication(project, nonstandard)['status'] == 'not_cataloged'


def test_post_commit_inspection_failure_is_nonfatal(tmp_path, monkeypatch):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    import ml_lab.artifacts.publication as publication
    with monkeypatch.context() as patch:
        patch.setattr(publication, 'inspect_xml_collection_publication',
                      lambda *args: (_ for _ in ()).throw(OSError('simulated inspect failure')))
        result = materialize_xml_collection(
            recipe, target, confirm=True, artifact_project_root=tmp_path)
    assert result['artifact_publication']['status'] == 'inspection_unavailable'
    assert target.exists() and Path(str(target) + '.collection.json').exists()
    assert inspect_xml_collection_publication(tmp_path, target)['status'] == 'verified'


def test_existing_verified_artifact_is_not_discarded_due_to_new_checkpoint(tmp_path):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path)
    materialize_xml_collection(recipe, target, confirm=True)
    start_checkpoint(recipe, target)
    state = inspect_xml_collection_publication(tmp_path, target)
    assert state['status'] == 'verified'
    assert state['checkpoints']['c5'] == 'present_non_authoritative'


def test_original_source_relocation_does_not_forge_lineage(tmp_path):
    from shutil import move
    old = tmp_path / 'old'; old.mkdir()
    recipe = recipe_for(old)
    target = output_for(old)
    published = materialize_xml_collection(
        recipe, target, confirm=True, artifact_project_root=old)
    new = tmp_path / 'new'
    move(str(old), str(new))
    relocated = inspect_xml_collection_publication(new, new / 'analysis/data/collection.csv')
    assert relocated['status'] == 'verified'
    assert relocated['artifact_id'] == published['artifact_publication']['artifact_id']
    assert relocated['authoritative_lineage_verified'] is False


def test_c7_interrupted_state_is_not_registered_as_complete(tmp_path, monkeypatch):
    recipe = recipe_for(tmp_path)
    target = output_for(tmp_path, 'interrupted.csv')
    import ml_lab.data.xml_collection_scale as scale
    with monkeypatch.context() as patch:
        patch.setattr(scale, '_extract_part',
                      lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('interrupted')))
        with pytest.raises(RuntimeError, match='interrupted'):
            materialize_xml_collection_scaled(
                recipe, target, confirm=True, artifact_project_root=tmp_path)
    publication = inspect_xml_collection_publication(tmp_path, target)
    assert publication['status'] == 'unpublished'
    assert publication['checkpoints']['c7'] == 'present_non_authoritative'
    assert publication['artifact_id'] is None
    assert not discover_internal_artifacts(tmp_path).artifacts
    assert inspect_xml_collection_scaled(target)['status'] == 'interrupted'


def test_export_and_recovery_routes_use_explicit_project_root_without_file_rewrites():
    root = Path(__file__).resolve().parents[1]
    route = (root / 'src/ml_lab/ui/blueprint.py').read_text(encoding='utf-8')
    assert 'artifact_project_root=project_root' in route
    assert 'result = resume_xml_collection_export(' in route
    assert 'result = regenerate_xml_collection(' in route
    export_ui = (root / 'src/ml_lab/ui/templates/ml_lab_ui/xml_collection_export.html').read_text()
    assert 'result.artifact_publication' in export_ui
    recovery_ui = (root / 'src/ml_lab/ui/templates/ml_lab_ui/xml_collection_provenance.html').read_text()
    assert 'Recovered artifact:' in recovery_ui
