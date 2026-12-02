import json
from pathlib import Path

import pytest
from ml_lab.artifacts import discover_internal_artifacts, resolve_internal_artifact
from ml_lab.artifacts.analysis_publication import publish_analysis, inspect_analysis_publication, DIRECTORY
from ml_lab.ui.internal_artifact_selection import read_internal_xml
from ml_lab.structured import atomic_node_statistics
from test_iaw06_xml_hia_bridge import collection, MANIFEST
from test_iaw07_artifact_browser import client


def setup_analysis(root):
    collection(root)
    source, metadata = read_internal_xml(root, MANIFEST)
    config = dict(source_revision='sha256:' + metadata['sha256'], node_id='/records/record/name',
                  variable_id='name', occurrence_policy='preserve', bins=None, min_samples=2)
    report = atomic_node_statistics(source, **{k:v for k,v in config.items() if k != 'source_revision'})
    return dict(source=source, metadata=metadata, configuration=config, report=report)


def test_publish_discover_idempotent_and_lineage(tmp_path):
    arguments = setup_analysis(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    result = publish_analysis(tmp_path, **arguments)
    assert result == publish_analysis(tmp_path, **arguments)
    path = result['descriptor']['primary_path']
    item, doc, lineage = inspect_analysis_publication(tmp_path, path)
    assert lineage == 'publication_matches'
    assert item.descriptor.observation_kind == 'result_only'
    assert not item.verification.authoritative_lineage_verified
    assert doc['configuration'] == arguments['configuration']
    assert doc['report'] == arguments['report']
    assert doc['source']['binding_digest'] == arguments['metadata']['internal_publication']['binding_digest']
    assert item.descriptor.artifact_id == resolve_internal_artifact(tmp_path, primary_path=path).descriptor.artifact_id
    assert {p: p.read_bytes() for p in before} == before
    assert len(list((tmp_path / DIRECTORY).iterdir())) == 1
    (tmp_path / 'analysis/data/xml_collection.csv').write_text('changed')
    stale, _, lineage = inspect_analysis_publication(tmp_path, path)
    assert stale.verification.status == 'verified' and lineage != 'publication_matches'
    with pytest.raises(ValueError):
        publish_analysis(tmp_path, **arguments)


def test_tamper_and_no_overwrite(tmp_path):
    args = setup_analysis(tmp_path)
    result = publish_analysis(tmp_path, **args)
    path = tmp_path / result['descriptor']['primary_path']
    doc = json.loads(path.read_text())
    doc['configuration']['min_samples'] = 3
    path.write_text(json.dumps(doc))
    before = path.read_bytes()
    item, _, _ = inspect_analysis_publication(tmp_path, result['descriptor']['primary_path'])
    assert item.verification.status == 'changed'
    with pytest.raises(ValueError, match='no overwrite'):
        publish_analysis(tmp_path, **args)
    assert path.read_bytes() == before


def test_invalid_report_and_external_project_refused(tmp_path):
    project = tmp_path / 'one'; project.mkdir()
    other = tmp_path / 'two'; other.mkdir()
    args = setup_analysis(project)
    with pytest.raises(ValueError):
        publish_analysis(other, **args)
    args['report'] = dict(args['report'], source_digest='sha256:' + '0'*64)
    with pytest.raises(ValueError):
        publish_analysis(project, **args)
    assert not (project / DIRECTORY).exists()
    assert not (other / DIRECTORY).exists()


def test_symlink_output_refused(tmp_path):
    project = tmp_path / 'project'; project.mkdir()
    outside = tmp_path / 'outside'; outside.mkdir()
    args = setup_analysis(project)
    (project / 'artifacts').mkdir(exist_ok=True)
    (project / DIRECTORY).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        publish_analysis(project, **args)
    assert not list(outside.iterdir())


def test_mounted_explicit_publication(tmp_path):
    c = client(tmp_path)
    args = setup_analysis(tmp_path)
    url = '/host/ml/workbench/structured'
    assert c.post(url, data={'section':'data','action':'select_internal','path':MANIFEST,
        'artifact_id':args['metadata']['internal_publication']['artifact_id']}).status_code == 200
    headers = {'X-ML-Lab-HIA':'explicit-atomic-statistics'}
    response = c.post(url+'/hierarchy/atomic', json=args['configuration'], headers=headers)
    assert response.status_code == 200
    assert 'publication' not in response.get_json()
    assert not (tmp_path / DIRECTORY).exists()
    headers['X-ML-Lab-Publish'] = 'explicit-analysis-publication'
    response = c.post(url+'/hierarchy/atomic', json=args['configuration'], headers=headers)
    assert response.status_code == 200
    descriptor = response.get_json()['publication']['descriptor']
    page = c.get('/host/ml/workbench/artifacts', query_string={'primary_path':descriptor['primary_path'], 'artifact_id':descriptor['artifact_id']})
    assert page.status_code == 200 and 'Saved analysis lineage' in page.get_data(as_text=True)


def test_changed_configuration_creates_distinct_publication(tmp_path):
    args = setup_analysis(tmp_path)
    first = publish_analysis(tmp_path, **args)
    args['configuration']['min_samples'] = 3
    args['report'] = atomic_node_statistics(args['source'], **{
        k: v for k, v in args['configuration'].items() if k != 'source_revision'})
    second = publish_analysis(tmp_path, **args)
    assert first['descriptor']['artifact_id'] != second['descriptor']['artifact_id']
    assert len([item for item in discover_internal_artifacts(tmp_path).artifacts
                if item.descriptor.kind == 'analysis_result']) == 2
    directory = tmp_path / DIRECTORY
    (directory / '.pending-test').write_text('partial')
    (directory / 'ordinary.json').write_text('{}')
    (directory / ('f'*64 + '.analysis.json')).write_text('{}')
    discovery = discover_internal_artifacts(tmp_path)
    assert len([item for item in discovery.artifacts if item.descriptor.kind == 'analysis_result']) == 2
    assert any(issue.path.endswith('f'*64 + '.analysis.json') for issue in discovery.issues)
    assert not any(issue.path.endswith('ordinary.json') for issue in discovery.issues)
    assert any(issue.path.endswith('.pending-test') and issue.status == 'incomplete' for issue in discovery.issues)
