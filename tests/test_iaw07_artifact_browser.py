from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from test_iaw06_xml_hia_bridge import collection, MANIFEST
from ml_lab.artifacts import resolve_internal_artifact


def test_template_compiles():
    templates = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/templates'
    Environment(loader=FileSystemLoader(templates)).get_template('ml_lab_ui/artifacts.html')


def client(project):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    app = flask.Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='test_iaw07', experiment_project_root=str(project)),
                           url_prefix='/host/ml')
    return app.test_client()


def test_inventory_detail_and_structure(tmp_path):
    c = client(tmp_path)
    collection(tmp_path, child=True)
    item = resolve_internal_artifact(tmp_path, primary_path=MANIFEST)
    query = {'primary_path': MANIFEST, 'artifact_id': item.descriptor.artifact_id}
    url = '/host/ml/workbench/artifacts'
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    listing = c.get(url)
    assert listing.status_code == 200
    assert listing.headers['Cache-Control'] == 'no-store'
    assert MANIFEST in listing.get_data(as_text=True)
    detail = c.get(url, query_string=query)
    assert detail.status_code == 200
    assert 'Publication members' in detail.get_data(as_text=True)
    structure = c.get(url, query_string={**query, 'inspect': 'structure'})
    assert structure.status_code == 200
    assert 'Observations not loaded' in structure.get_data(as_text=True)
    assert 'Separate child table' in structure.get_data(as_text=True)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_project_isolation_stale_identity_and_invalid_selection(tmp_path):
    a = tmp_path / 'a'; a.mkdir()
    b = tmp_path / 'b'; b.mkdir()
    c = client(b)
    collection(a)
    item = resolve_internal_artifact(a, primary_path=MANIFEST)
    url = '/host/ml/workbench/artifacts'
    assert 'No internal publications' in c.get(url).get_data(as_text=True)
    assert c.get(url, query_string={'primary_path': MANIFEST, 'artifact_id': item.descriptor.artifact_id}).status_code == 400
    collection(b)
    assert c.get(url, query_string={'primary_path': MANIFEST, 'artifact_id': 'stale'}).status_code == 400
    assert c.get(url, query_string={'primary_path': '../a/' + MANIFEST, 'artifact_id': item.descriptor.artifact_id}).status_code == 400
