"""ML-COL-01: automatic full-group selection is complete and population-safe."""
import json
from pathlib import Path

import pytest

from ml_lab import data
from ml_lab.data.xml_collection_recipe import (
    build_xml_collection_recipe, prepare_full_xml_collection_recipe,
)
from ml_lab.data.xml_collection_export import (
    materialize_xml_collection, preview_xml_collection_export,
)
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_null_export import read_null_aware_collection_table
from ml_lab.data.xml_relational_export import RECORD_ID, PARENT_ID
from ml_lab.data.xml_selection import build_xml_record_selection


def _prepare(tmp_path, documents):
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    for name, xml in documents.items():
        (inputs / name).write_text(xml, encoding='utf-8')
    inventory = data.inventory_xml_collection(inputs)
    report = data.compare_xml_collection(inventory)
    selected = sorted(documents)
    catalog, recipe = prepare_full_xml_collection_recipe(inventory, report, selected)
    # Independently derive the canonical field union at the actual XML roots.
    expected = set()
    for name in selected:
        artifact = data.inspect_xml_structure(inputs / name)
        root = min(artifact.element_profiles, key=lambda profile: profile.depth)
        expected.update(field.field_id for field in build_xml_record_selection(
            artifact, root.canonical_path, include_empty_leaf_fields=True).fields)
    assert set(recipe['selected_field_ids']) == expected
    assert catalog['full_group_field_count'] == len(expected)
    assert recipe['structural_recipe_validated'] and not recipe['merge_authorized']
    return inputs, inventory, report, catalog, recipe


@pytest.mark.parametrize('suffix', ['csv', 'tsv'])
def test_full_group_document_metadata_and_recursive_populations(tmp_path, suffix):
    docs = {
        'a.xml': '''<report site="A"><metadata><note/></metadata><records>
        <row id="a1"><value>1</value><event><state>ok</state></event><event><state/></event></row>
        <row id="a2"><value>2</value></row></records><flag>x</flag><flag>y</flag></report>''',
        'b.xml': '''<report site="B"><records>
        <row id="b1"><value>3</value><event><state>idle</state></event></row>
        <row id="b2"><value>4</value></row></records><flag>z</flag></report>''',
    }
    inputs, inventory, report, catalog, recipe = _prepare(tmp_path, docs)
    assert recipe['record_root_canonical_path'] == '/report'
    options = {o['canonical_path']: o for o in catalog['record_root_options']}
    assert not options['/report/records/row']['covers_all_fields']
    assert options['/report']['covers_all_fields']
    assert all(r['strategy'] == 'separate_table' for r in recipe['rules'])
    preview = preview_xml_collection_export(recipe)
    assert len(preview['rows']) == 2
    assert preview['rows'][0]['metadata/note'] == ''
    assert preview['rows'][1]['metadata/note'] is None
    before = {p.name: p.read_bytes() for p in inputs.iterdir()}
    outputs = []
    for name, export in [('regular', materialize_xml_collection),
                         ('scaled', materialize_xml_collection_scaled)]:
        output = tmp_path / f'{name}.{suffix}'
        manifest = export(recipe, output, confirm=True)
        tables = {'main': read_null_aware_collection_table(output)}
        for pop in manifest['relationships']['children']:
            item = next(x for x in manifest['child_datasets'] if x['name'] == pop['name'])
            tables[pop['structural_path']] = read_null_aware_collection_table(
                item['path'], manifest=Path(str(output) + '.collection.json'))
        main = {row['@site']: row for row in tables['main']}
        rows = {row['@id']: row for row in tables['/report/records/row']}
        events = tables['/report/records/row/event']
        flags = tables['/report/flag']
        assert len(main) == 2 and len(rows) == 4 and len(events) == 3 and len(flags) == 3
        assert rows['a1'][PARENT_ID] == rows['a2'][PARENT_ID] == main['A'][RECORD_ID]
        assert rows['b1'][PARENT_ID] == rows['b2'][PARENT_ID] == main['B'][RECORD_ID]
        assert [r[PARENT_ID] for r in events].count(rows['a1'][RECORD_ID]) == 2
        assert {r[PARENT_ID] for r in events} == {rows['a1'][RECORD_ID], rows['b1'][RECORD_ID]}
        assert sorted(r['state'] for r in events) == ['', 'idle', 'ok']
        assert main['A']['metadata/note'] == '' and main['B']['metadata/note'] is None
        assert json.loads(main['B']['Comments'])['metadata/note'] == 'path_absent'
        assert [r[PARENT_ID] for r in flags].count(main['A'][RECORD_ID]) == 2
        outputs.append(tables)
    assert outputs[0] == outputs[1]
    assert {p.name: p.read_bytes() for p in inputs.iterdir()} == before
    # Explicit record-root selection still has its original scope and units.
    custom = build_xml_collection_recipe(inventory, report, ['a.xml', 'b.xml'],
        '/report/records/row', ['text:/report/records/row/value'], acknowledge_variants=True)
    assert custom['record_root_canonical_path'] == '/report/records/row'
    assert len(preview_xml_collection_export(custom)['rows']) == 4


def test_nested_root_with_complete_fields_cannot_bypass_outer_population(tmp_path):
    docs = {
        'a.xml': '<doc><outer><inner><v>1</v></inner><inner><v>2</v></inner></outer><outer/></doc>',
        'b.xml': '<doc><outer><inner><v>3</v></inner><inner><v>4</v></inner></outer><outer/></doc>',
    }
    _, _, _, catalog, recipe = _prepare(tmp_path, docs)
    options = {o['canonical_path']: o for o in catalog['record_root_options']}
    assert options['/doc/outer/inner']['covers_all_fields']
    assert options['/doc/outer/inner']['inside_repeated_population']
    assert recipe['record_root_canonical_path'] in {'/doc', '/doc/outer'}
    preview = preview_xml_collection_export(recipe)
    relationships = preview['relationships']
    outer = relationships['main'] if recipe['record_root_canonical_path'] == '/doc/outer' else next(
        p for p in relationships['children'] if p['structural_path'] == '/doc/outer')
    outer_rows = preview['rows'] if outer['name'] == 'main' else preview['child_tables'][outer['name']]['sample_rows']
    inner = next(p for p in relationships['children'] if p['structural_path'] == '/doc/outer/inner')
    inner_rows = preview['child_tables'][inner['name']]['sample_rows']
    assert len(outer_rows) == 4 and len(inner_rows) == 4
    assert len({r[RECORD_ID] for r in outer_rows} - {r[PARENT_ID] for r in inner_rows}) == 2


def test_no_group_candidate_still_uses_complete_coverage(tmp_path):
    docs = {
        'a.xml': '<doc><metadata><site>A</site></metadata><rows><row><a>1</a><b>2</b></row></rows></doc>',
        'b.xml': '<doc><rows><row><a>3</a><b>4</b><c>5</c></row></rows></doc>',
    }
    _, _, report, catalog, recipe = _prepare(tmp_path, docs)
    assert not any(g['shared_record_root_candidates'] for g in report.to_record()['groups'])
    assert recipe['record_root_canonical_path'] == '/doc'
    assert catalog['full_group_field_count'] == 4
    rows = preview_xml_collection_export(recipe)['rows']
    assert rows[0]['metadata/site'] == 'A' and rows[1]['metadata/site'] is None
    assert rows[0]['rows/row/c'] is None and rows[1]['rows/row/c'] == '5'


def test_namespace_aliases_do_not_inflate_full_group_field_coverage(tmp_path):
    docs = {
        'a.xml': '<a:doc xmlns:a="https://example.invalid/ns"><a:site>A</a:site><a:row><a:v>1</a:v></a:row><a:row><a:v>2</a:v></a:row></a:doc>',
        'b.xml': '<b:doc xmlns:b="https://example.invalid/ns"><b:site>B</b:site><b:row><b:v>3</b:v></b:row><b:row><b:v>4</b:v></b:row></b:doc>',
    }
    _, _, _, catalog, recipe = _prepare(tmp_path, docs)
    assert catalog['full_group_field_count'] == 2
    preview = preview_xml_collection_export(recipe)
    assert len(preview['rows']) == 2
    assert len(preview['child_tables']) == 1
    assert len(next(iter(preview['child_tables'].values()))['sample_rows']) == 4
