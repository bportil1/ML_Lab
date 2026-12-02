"""Keep nested must tolerate optional descendants in each branch occurrence."""
from __future__ import annotations

import json

import pytest

from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import (
    materialize_xml_collection, preview_xml_collection_export,
)
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_collection_provenance import provenance_path, verify_collection_event
from ml_lab.data.xml_null_export import read_null_aware_collection_table
from ml_lab.data.xml_similarity import compare_xml_collection


def _recipe(root, *, single_field=False):
    root.mkdir(exist_ok=True)
    a = root / 'a.xml'
    b = root / 'b.xml'
    a.write_text('''<rows xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><item>
    <tag><name>A</name><value>1</value></tag>
    <tag><name>B</name></tag>
    <tag><name>C</name><value/></tag>
    <tag><name>D</name><value xsi:nil="true"/></tag>
    </item><item><tag><name>E</name><value xsi:nil="true"/></tag>
    <tag><name>F</name><value xsi:nil="1"/></tag></item>
    <item><tag><name>I</name></tag><tag><name>J</name></tag></item></rows>''', encoding='utf-8')
    b.write_text('''<rows><item><tag><name>G</name><value>2</value></tag>
    <tag><name>H</name><value>3</value></tag></item></rows>''', encoding='utf-8')
    inventory = inventory_xml_collection(root)
    fields = ['text:/rows/item/tag/value']
    if not single_field:
        fields.insert(0, 'text:/rows/item/tag/name')
    recipe = build_xml_collection_recipe(
        inventory, compare_xml_collection(inventory), ['a.xml', 'b.xml'],
        '/rows/item', fields, allow_missing_fields=True, acknowledge_variants=True,
        rules=[{'branch_canonical_path': '/rows/item/tag', 'strategy': 'keep_nested'}],
    )
    assert recipe['status'] == 'ready_for_collection_preview', recipe['blocking_reasons']
    return recipe


def _check(rows, *, serialized=False, single_field=False):
    assert [(r['__source_file'], str(r['__source_row'])) for r in rows] == [
        ('a.xml', '1'), ('a.xml', '2'), ('a.xml', '3'), ('b.xml', '1')]
    values = [json.loads(r['tag']) if serialized else r['tag'] for r in rows]
    assert [[item['value'] for item in group] for group in values] == [
        ['1', None, '', None], [None, None], [None, None], ['2', '3']]
    if not single_field:
        assert [[item['name'] for item in group] for group in values] == [
            ['A', 'B', 'C', 'D'], ['E', 'F'], ['I', 'J'], ['G', 'H']]
    assert all(r['Comments'] == '' for r in rows)


@pytest.mark.parametrize('single_field', [False, True])
def test_preview_and_both_exporters_keep_optional_descendants(tmp_path, single_field):
    source = tmp_path / 'inputs'
    recipe = _recipe(source, single_field=single_field)
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    preview = preview_xml_collection_export(recipe)
    assert preview['no_files_written']
    _check(preview['rows'], single_field=single_field)
    assert not list(tmp_path.glob('*.csv'))
    for index, exporter in enumerate((materialize_xml_collection, materialize_xml_collection_scaled)):
        output = tmp_path / f'combined{index}.csv'
        manifest = exporter(recipe, output, confirm=True)
        assert manifest['main_dataset']['row_count'] == 4
        _check(read_null_aware_collection_table(output), serialized=True, single_field=single_field)
        assert verify_collection_event(provenance_path(output))['status'] == 'verified'
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original


def test_c5_route_optional_nested_fields(tmp_path):
    pytest.importorskip('flask')
    from ml_lab.ui import create_app
    recipe = _recipe(tmp_path / 'inputs')
    client = create_app(config={'TESTING': True, 'ML_LAB_EXPERIMENT_PROJECT_ROOT': str(tmp_path)}).test_client()
    output = tmp_path / 'analysis/data/combined.csv'
    form = {'recipe_json': json.dumps(recipe), 'output': str(output)}
    path = '/data/xml/collection/export'
    response = client.post(path, data={**form, 'mode': 'preview'})
    assert response.status_code == 200
    assert b'Combined preview' in response.data
    assert not output.exists()
    response = client.post(path, data={**form, 'mode': 'export', 'confirm': '1'})
    assert response.status_code == 200
    _check(read_null_aware_collection_table(output), serialized=True)
