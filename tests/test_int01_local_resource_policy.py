"""INT-01-03D.5: offline scientific paths and the owner browser boundary."""
from __future__ import annotations

from collections import defaultdict
import socket
import urllib.request

import pytest

from ml_lab.ui.browser_policy import LOCAL_RESOURCE_POLICY, restrict_browser_resources


class Headers:
    """Minimal header multimap; pure tests do not require optional Flask."""
    def __init__(self):
        self.values = defaultdict(list)

    def getlist(self, key):
        return self.values[key][:]

    def add(self, key, value):
        self.values[key].append(value)

    def __setitem__(self, key, value):
        self.values[key] = [value]


class Response:
    def __init__(self, mimetype):
        self.mimetype = mimetype
        self.headers = Headers()


def test_policy_preserves_local_graph_api_styles_and_exports():
    directives = dict((parts[0], parts[1:]) for parts in
                      (item.split() for item in LOCAL_RESOURCE_POLICY.split(';')))
    assert directives['default-src'] == ["'none'"]
    assert directives['script-src'] == ["'self'"]
    assert directives['connect-src'] == ["'self'"]
    assert directives['style-src'] == ["'self'", "'unsafe-inline'"]
    assert directives['img-src'] == ["'self'", 'data:', 'blob:']
    assert directives['base-uri'] == directives['object-src'] == directives['frame-src'] == ["'none'"]
    assert directives['form-action'] == ["'self'"]
    assert 'frame-ancestors' not in directives
    assert 'unsafe-eval' not in LOCAL_RESOURCE_POLICY
    assert 'http:' not in LOCAL_RESOURCE_POLICY and 'https:' not in LOCAL_RESOURCE_POLICY


@pytest.mark.parametrize('mime', ['text/html', 'application/xhtml+xml', 'image/svg+xml'])
def test_document_policy_is_additive_idempotent_and_independent_of_host_permission(monkeypatch, mime):
    monkeypatch.setenv('PAH_EXTERNAL_POLICY_ALLOW', '1')
    response = Response(mime)
    response.headers.add('Content-Security-Policy', "default-src 'none'")
    assert restrict_browser_resources(response) is response
    monkeypatch.setenv('PAH_EXTERNAL_POLICY_ALLOW', '0')
    restrict_browser_resources(response)
    assert response.headers.getlist('Content-Security-Policy') == ["default-src 'none'", LOCAL_RESOURCE_POLICY]
    assert response.headers.getlist('X-DNS-Prefetch-Control') == ['off']


@pytest.mark.parametrize('mime', ['application/json', 'text/csv', 'text/javascript', 'text/css'])
def test_non_document_responses_are_unchanged(mime):
    response = Response(mime)
    assert restrict_browser_resources(response) is response
    assert not response.headers.values


@pytest.fixture
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Offline operation attempted DNS or network connection')
    monkeypatch.setattr(urllib.request, 'urlopen', forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket.socket, 'connect_ex', forbidden)
    monkeypatch.setenv('PAH_LOCAL_ONLY', '1')


def test_local_dataset_readers_and_profiling_work_without_network(tmp_path, no_network):
    from ml_lab import data
    from ml_lab.classification.data import load_csv_dataset as classification
    from ml_lab.clustering.data import load_csv_dataset as clustering
    from ml_lab.regression.data import load_csv_dataset as regression
    from ml_lab.representation.data import load_csv_features as representation
    from ml_lab.energy_based.training.data import load_csv_features as energy
    from ml_lab.generative.gan.data import load_csv_features as gan
    source = tmp_path / 'sample.csv'
    source.write_text('feature,label,target\n1,0,2\n2,1,4\n3,0,6\n4,1,8\n')
    assert classification([source])[0].shape == (4, 2)
    assert clustering([source])[0].shape == (4, 3)
    assert regression([source])[0].shape == (4, 2)
    for loader in (representation, energy, gan):
        assert loader([source]).shape == (4, 3)
    assert data.read_dataset_frame(source).shape == (4, 3)
    assert data.profile_file(source).to_record()['summary']['profiled_row_count'] == 4


@pytest.mark.parametrize('source', ['https://example.invalid/dataset.csv', 's3://example.invalid/dataset.csv', 'file://example.invalid/dataset.csv'])
def test_remote_uri_is_not_a_dataset_transport(tmp_path, monkeypatch, no_network, source):
    from ml_lab import data
    from ml_lab.classification.data import load_csv_dataset as classification
    from ml_lab.clustering.data import load_csv_dataset as clustering
    from ml_lab.regression.data import load_csv_dataset as regression
    from ml_lab.representation.data import load_csv_features as representation
    from ml_lab.energy_based.training.data import load_csv_features as energy
    from ml_lab.generative.gan.data import load_csv_features as gan
    monkeypatch.chdir(tmp_path)
    for loader in (classification, clustering, regression, representation, energy, gan):
        with pytest.raises(FileNotFoundError):
            loader([source])
    with pytest.raises(FileNotFoundError):
        data.inspect_file(source)


def test_relative_and_compressed_csv_inputs_remain_supported(tmp_path, monkeypatch, no_network):
    import gzip
    from ml_lab.classification.data import load_csv_dataset
    monkeypatch.chdir(tmp_path)
    with gzip.open('features.csv.gz', 'wt', encoding='utf-8') as stream:
        stream.write('feature,label\n1,0\n2,1\n')
    X, y = load_csv_dataset(['features.csv.gz'])
    assert X['feature'].tolist() == [1, 2]
    assert y.tolist() == [0, 1]


def test_xml_external_reference_does_not_trigger_a_fetch(tmp_path, no_network):
    from ml_lab import data
    # XML namespace identifiers and schema locations are not transport requests.
    source = tmp_path / 'schema.xml'
    source.write_text('<rows xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                      'xsi:noNamespaceSchemaLocation="https://example.invalid/schema.xsd">'
                      '<row><value>1</value></row></rows>')
    assert data.inspect_file(source).parse_status == 'parsed'
    entity = tmp_path / 'entity.xml'
    entity.write_text('<!DOCTYPE rows [<!ENTITY remote SYSTEM "https://example.invalid/entity">]>'
                      '<rows><row>&remote;</row></rows>')
    assert data.inspect_file(entity).parse_status == 'failed'


@pytest.mark.parametrize('extended', [False, True])
@pytest.mark.parametrize('mount', ['/', '/host/ml'])
def test_actual_blueprint_applies_policy_only_to_its_documents(tmp_path, extended, mount):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint as extended_factory
    from ml_lab.ui.blueprint import create_ui_blueprint as legacy_factory
    app = flask.Flask(__name__)
    app.config.update(TESTING=True, SECRET_KEY='offline-fixture')
    factory = extended_factory if extended else legacy_factory
    bp = factory(experiment_project_root=tmp_path,
                 profile_output_root=tmp_path / 'profiles', derived_output_root=tmp_path / 'derived')
    bp.add_url_rule('/policy-fixture.svg', 'policy_fixture_svg',
                    lambda: flask.Response('<svg/>', mimetype='image/svg+xml'))
    app.register_blueprint(bp, url_prefix=mount)
    app.add_url_rule('/host-only', 'host_only', lambda: '<html>host</html>')
    client = app.test_client()
    prefix = mount.rstrip('/')
    page = client.get(prefix + '/data')
    assert page.status_code == 200
    assert LOCAL_RESOURCE_POLICY in page.headers.getlist('Content-Security-Policy')
    assert page.headers['X-DNS-Prefetch-Control'] == 'off'
    script = client.get(prefix + '/static/ml_lab_tables.js')
    assert script.status_code == 200
    assert 'Content-Security-Policy' not in script.headers
    svg = client.get(prefix + '/policy-fixture.svg')
    assert svg.status_code == 200
    assert LOCAL_RESOURCE_POLICY in svg.headers.getlist('Content-Security-Policy')
    assert 'Content-Security-Policy' not in client.get('/host-only').headers
