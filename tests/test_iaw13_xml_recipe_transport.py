"""Regression: complete C4 recipes must reach C5 regardless of JSON size."""
from __future__ import annotations

import json

import pytest

from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.data.xml_collection_export import (
    preview_xml_collection_export, XmlCollectionExportError,
)


def _large_recipe(root):
    (root / 'a.xml').write_text('<rows><item><value>2</value></item></rows>')
    (root / 'b.xml').write_text('<rows><item><value>3</value></item></rows>')
    inventory = inventory_xml_collection(root)
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), ['a.xml', 'b.xml'],
        '/rows/item', ['text:/rows/item/value'],
    )
    # Valid JSON whitespace increases the submitted size without fabricating
    # producer evidence, changing recipe semantics, or requiring huge fixtures.
    text = json.dumps(recipe) + ' ' * 1_100_000
    assert len(text) > 1_000_000
    return text


def test_oversized_recipe_backend_keeps_source_validation(tmp_path):
    recipe = json.loads(_large_recipe(tmp_path))
    report = preview_xml_collection_export(recipe)
    assert report['sample_row_count'] == 2
    (tmp_path / 'a.xml').write_text('<rows><item><value>9</value></item></rows>')
    with pytest.raises(XmlCollectionExportError, match='changed'):
        preview_xml_collection_export(recipe)


def test_oversized_recipe_preview_and_confirmed_export(tmp_path):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    app = flask.Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='iaw13', experiment_project_root=tmp_path),
                           url_prefix='/tools/ml-lab')
    client = app.test_client()
    url = '/tools/ml-lab/data/xml/collection/export'
    output = tmp_path / 'analysis/data/combined.csv'
    output.parent.mkdir(parents=True)
    form = {'recipe_json': _large_recipe(tmp_path), 'output': str(output)}
    response = client.post(url, data={**form, 'mode': 'preview'})
    assert response.status_code == 200
    assert b'Combined preview' in response.data
    assert not output.exists()
    response = client.post(url, data={**form, 'mode': 'export'})
    assert response.status_code == 400
    assert not output.exists()
    response = client.post(url, data={**form, 'mode': 'export', 'confirm': '1'})
    assert response.status_code == 200
    assert output.exists()
    # The request-scoped policy must not change the host configuration.
    assert app.config.get('MAX_CONTENT_LENGTH') is None
    # A changed source still fails even when the form is large.
    (tmp_path / 'a.xml').write_text('<rows><item><value>9</value></item></rows>')
    response = client.post(url, data={**form, 'mode': 'preview'})
    assert response.status_code == 400
    assert b'changed since C4 validation' in response.data

    # An explicit deployment-wide body policy is outside the form budget;
    # the collection hook must not disable it.
    app.config['MAX_CONTENT_LENGTH'] = 100_000
    response = client.post(url, data={**form, 'mode': 'preview'})
    assert response.status_code == 413
    assert app.config['MAX_CONTENT_LENGTH'] == 100_000
