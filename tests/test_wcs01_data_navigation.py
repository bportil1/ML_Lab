"""Navigation-only consolidation: both template rendering and mounted links."""
from pathlib import Path
from types import SimpleNamespace
import re

import pytest
from jinja2 import Environment, FileSystemLoader

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
ENV = Environment(loader=FileSystemLoader(UI / 'templates'), autoescape=True)


def _render(template, endpoint, **values):
    request = SimpleNamespace(blueprint='ml', endpoint='ml.' + endpoint,
                              args={}, values={}, view_args={})
    def url_for(endpoint, **kwargs):
        return '/mounted/' + endpoint.split('.')[-1] + (
            '#' + kwargs['_anchor'] if '_anchor' in kwargs else '')
    return ENV.get_template('ml_lab_ui/' + template + '.html').render(
        request=request, url_for=url_for, workspace_scope='test',
        workspace_tools=[], version='test', **values)


@pytest.mark.parametrize('endpoint,selected', [('data_lab','Tabular Data'),
    ('data_transform','Tabular Data'), ('data_provenance','Tabular Data'),
    ('data_compare','Tabular Data'), ('experiment_dataset','Tabular Data'), ('xml_workbench','XML Data')])
def test_legacy_factory_has_two_data_children(endpoint, selected):
    html = _render('base', endpoint)
    nav = re.search(r'aria-label="Data subsections">(.*?)</nav>', html, re.S)[1]
    assert nav.count('<a ') == 2
    assert 'aria-current="page">' + selected + '</a>' in nav
    assert 'Post-Collection' not in html


def test_tabular_actions_and_xml_return_path_render_without_flask():
    tabular = _render('data', 'data_lab')
    assert 'id="dataset-actions"' in tabular
    for endpoint in ('data_transform', 'data_provenance', 'data_compare'):
        assert 'href="/mounted/' + endpoint + '"' in tabular
    assert 'experiment_dataset' not in tabular  # Requires a signed source token.
    xml = _render('xml_workbench', 'xml_workbench')
    assert '/mounted/data_lab#dataset-actions' in xml
    assert 'Postcollection Utilities' not in tabular + xml


def test_export_result_links_to_source_and_retains_provenance():
    result = {'main_dataset': {'row_count': 1, 'path': 'analysis/data/x.csv'},
              'child_datasets': [], 'provenance': {'path': 'event.json'},
              'artifact_publication': None}
    html = _render('xml_collection_export', 'xml_collection_export', result=result,
                   exported_source_url='/mounted/source/signed',
                   collection_provenance_url='/mounted/provenance/event',
                   workbench_select_url='/mounted/select', workbench_activated=False)
    for path in ('/mounted/source/signed','/mounted/provenance/event','/mounted/select'):
        assert 'href="' + path + '"' in html
    assert 'Inspect publication' not in html  # No fabricated publication identity.


def test_mounted_legacy_redirect_and_source_specific_actions(tmp_path):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    source = tmp_path / 'values.csv'
    source.write_text('x,y\n1,2\n3,4\n')
    original = source.read_bytes()
    app = flask.Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='wcs', experiment_project_root=str(tmp_path)),
                           url_prefix='/pah/ml')
    client = app.test_client()
    retired = client.get('/pah/ml/workbench/postcollection')
    assert retired.status_code == 302
    assert retired.headers['Location'] == '/pah/ml/data#dataset-actions'
    home = client.get('/pah/ml/data')
    assert home.status_code == 200
    assert b'/pah/ml/workbench/artifacts' in home.data
    assert b'Post-Collection Utilities' not in home.data
    inventory = client.post('/pah/ml/data', data={'paths': str(source)})
    assert inventory.status_code == 200
    match = re.search(r'href="([^"]+)"[^>]*>Open source</a>', inventory.get_data(as_text=True))
    assert match
    opened = client.get(match[1])
    assert opened.status_code == 200
    for label in (b'Transform this source', b'Trace provenance', b'Use in experiment'):
        assert label in opened.data
    assert source.read_bytes() == original
