import pytest
from ml_lab.structured import StructuredContractError, source_sha256
from ml_lab.artifacts import resolve_internal_artifact
from ml_lab.ui.internal_artifact_selection import read_internal_xml, enforce_verified_mappings
from ml_lab.ui.structured_workbench import read_source
from test_iaw06_xml_hia_bridge import collection, MANIFEST
from test_iaw07_artifact_browser import client


def test_verified_source_and_revision(tmp_path):
    collection(tmp_path, child=True)
    identity = resolve_internal_artifact(tmp_path, primary_path=MANIFEST).descriptor.artifact_id
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    source, meta = read_internal_xml(tmp_path, MANIFEST, artifact_id=identity)
    assert meta['topology'] == 'tree' and meta['rows'] == 4
    assert {'node_id': '/records/record/name', 'variable_id': 'name'} in meta['verified_mappings']
    assert meta['internal_publication']['child_tables']
    reopened, _ = read_source(tmp_path, MANIFEST, meta['kind'], meta['sha256'])
    assert source_sha256(reopened) == source_sha256(source)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    with pytest.raises(StructuredContractError, match='changed'):
        read_internal_xml(tmp_path, MANIFEST, '0' * 64)
    with pytest.raises(StructuredContractError, match='changed'):
        read_internal_xml(tmp_path, MANIFEST, artifact_id='stale')
    with pytest.raises(ValueError):
        read_internal_xml(tmp_path, '../' + MANIFEST)
    (tmp_path / 'analysis/data/xml_collection.csv').write_text('tampered')
    with pytest.raises(ValueError):
        read_source(tmp_path, MANIFEST, meta['kind'], meta['sha256'])


def test_mappings_fail_closed(tmp_path):
    collection(tmp_path)
    _, meta = read_internal_xml(tmp_path, MANIFEST)
    valid = {'node_id': '/records/record/name', 'variable_id': 'name'}
    wrong = {'node_id': '/records', 'variable_id': 'name'}
    enforce_verified_mappings(meta, valid)
    for payload in (wrong, {'mappings': [wrong]}, {'neighbors': [wrong]},
                    {'conditioning': [wrong]}, {'preceding_mappings': [wrong]},
                    {'context': wrong}, {'target': wrong}):
        with pytest.raises(StructuredContractError, match='eligible verified'):
            enforce_verified_mappings(meta, payload)
    enforce_verified_mappings({'kind': 'auto'}, wrong)


def test_exploded_records_structure_only(tmp_path):
    collection(tmp_path, explode=True)
    source, meta = read_internal_xml(tmp_path, MANIFEST)
    assert source.nodes and not source.observations
    assert not meta['verified_mappings']


def test_mounted_handoff_and_stale_selection(tmp_path):
    c = client(tmp_path)
    collection(tmp_path)
    identity = resolve_internal_artifact(tmp_path, primary_path=MANIFEST).descriptor.artifact_id
    url = '/host/ml/workbench/structured'
    response = c.post(url, data={'section': 'data', 'action': 'select_internal', 'path': MANIFEST, 'artifact_id': identity})
    assert response.status_code == 200
    assert 'Verified internal XML collection' in response.get_data(as_text=True)
    assert c.get(url + '?section=profiling').status_code == 200
    overview = c.get(url + '/hierarchy').get_json()
    assert overview['available']
    (tmp_path / 'analysis/data/xml_collection.csv').write_text('tampered')
    assert c.get(url + '/hierarchy').status_code == 409
    assert c.get(url).status_code == 400


def test_sandbox_binding_plan_verified(tmp_path):
    from ml_lab.ui.internal_artifact_selection import enforce_verified_binding_plan
    from ml_lab.structured import ObservationBindingPlan, VariableBinding
    collection(tmp_path)
    source, meta = read_internal_xml(tmp_path, MANIFEST)
    def plan(node):
        return ObservationBindingPlan(source_digest=source_sha256(source), observation_unit='record',
                                      variables=(VariableBinding('name', (node,)),)).to_dict()
    enforce_verified_binding_plan(meta, plan('/records/record/name'))
    with pytest.raises(StructuredContractError):
        enforce_verified_binding_plan(meta, plan('/records'))


def test_templates_compile():
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    env = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/templates'))
    for name in ('artifacts', 'workbench_structured'):
        env.get_template('ml_lab_ui/' + name + '.html')
