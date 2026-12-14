"""ML-COL-03: collection-wide rules and exact missingness across source variants."""
import json
from pathlib import Path

import pytest

from ml_lab import data
from ml_lab.data.xml_collection_export import (
    XmlCollectionExportError, materialize_xml_collection, preview_xml_collection_export,
)
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_null_export import read_null_aware_collection_table
from ml_lab.data.xml_recipe_catalog import reopen_xml_recipe


def _recipe(tmp_path, docs, fields, strategy, branch='/rows/item/tag', **options):
    source = tmp_path / 'sources'
    source.mkdir()
    for filename, text in docs.items():
        (source / filename).write_text(text, encoding='utf-8')
    inventory = data.inventory_xml_collection(source)
    recipe = build_xml_collection_recipe(inventory, data.compare_xml_collection(inventory),
        sorted(docs), '/rows/item', fields, acknowledge_variants=True,
        rules=[{'branch_canonical_path': branch, 'strategy': strategy, **options}])
    assert recipe['structural_recipe_validated'], recipe['blocking_reasons']
    return source, recipe


def _both(tmp_path, recipe, suffix='csv'):
    results = []
    for label, export in [('regular', materialize_xml_collection), ('scaled', materialize_xml_collection_scaled)]:
        output = tmp_path / f'{label}.{suffix}'
        manifest = export(recipe, output, confirm=True)
        results.append((read_null_aware_collection_table(output), manifest['main_dataset']['columns'],
                        manifest['column_lineage']))
    assert results[0] == results[1]
    assert (tmp_path / f'regular.{suffix}').read_bytes() == (tmp_path / f'scaled.{suffix}').read_bytes()
    return results[0]


@pytest.mark.parametrize('strategy,expected,column', [
    ('join', ['a|b', 'c', None], 'tag'),
    ('first', ['a', 'c', None], 'tag'),
    ('last', ['b', 'c', None], 'tag'),
    ('explode_rows', ['a', 'b', 'c', None], 'tag'),
    ('count', ['2', '1', None], 'tag.__count'),
])
def test_rules_align_repeated_singleton_and_absent_sources(tmp_path, strategy, expected, column):
    docs = {'a.xml': '<rows><item><tag>a</tag><tag>b</tag></item></rows>',
            'b.xml': '<rows><item><tag>c</tag></item></rows>',
            'c.xml': '<rows><item/></rows>'}
    source, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag'], strategy, join_delimiter='|')
    assert recipe['selected_sources'][1]['active_repeated_branches'] == ['/rows/item/tag']
    assert recipe['selected_sources'][2]['active_repeated_branches'] == []
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    preview = preview_xml_collection_export(recipe)
    assert [None if row[column] is None else str(row[column]) for row in preview['rows']] == expected
    rows, headers, lineage = _both(tmp_path, recipe, 'tsv' if strategy == 'count' else 'csv')
    assert headers == ['__source_file', '__source_row', column, 'Comments']
    assert [row[column] for row in rows] == expected
    assert json.loads(rows[-1]['Comments']) == {column: 'path_absent'}
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


def test_count_identity_survives_optional_descendants_and_zero_counts(tmp_path):
    docs = {'a.xml': '<rows><item><tag><x>1</x><y>2</y></tag><tag><x>3</x></tag></item><item/></rows>',
            'b.xml': '<rows><item><tag><x>4</x></tag></item></rows>',
            'c.xml': '<rows><item/></rows>'}
    _, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag/x', 'text:/rows/item/tag/y'], 'count')
    rows, headers, lineage = _both(tmp_path, recipe)
    assert headers == ['__source_file', '__source_row', 'tag.__count', 'Comments']
    assert [r['tag.__count'] for r in rows] == ['2', '0', '1', None]
    assert rows[1]['Comments'] == rows[2]['Comments'] == ''
    assert json.loads(rows[3]['Comments']) == {'tag.__count': 'path_absent'}
    assert lineage['main'][0]['field_ids'] == ['text:/rows/item/tag/x', 'text:/rows/item/tag/y']


def test_exploded_null_reasons_are_occurrence_specific(tmp_path):
    docs = {'a.xml': '''<rows xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><item>
                <tag><v>\\N</v></tag><tag><v xsi:nil="true"/></tag><tag/><tag><v/></tag>
                </item><item><label>L</label><tag><v>ok</v></tag></item></rows>''',
            'b.xml': '<rows><item><label>B</label><tag><v>\\E</v></tag></item></rows>'}
    _, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag/v', 'text:/rows/item/label'], 'explode_rows')
    rows, headers, _ = _both(tmp_path, recipe, 'tsv')
    assert [r['tag/v'] for r in rows] == [r'\N', None, None, '', 'ok', r'\E']
    assert [json.loads(r['Comments']) if r['Comments'] else {} for r in rows] == [
        {'label': 'path_absent'}, {'label': 'path_absent', 'tag/v': 'explicit_xsi_nil'},
        {'label': 'path_absent', 'tag/v': 'path_absent'}, {'label': 'path_absent'}, {}, {}]
    assert '__source_occurrence_null_reasons' not in headers
    assert all('__source_occurrence_null_reasons' not in r for r in preview_xml_collection_export(recipe)['rows'])


def test_join_no_observed_values_not_empty(tmp_path):
    docs = {'a.xml': '''<rows xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><item>
                <tag><v xsi:nil="true"/></tag><tag/></item>
                <item><tag><v/></tag></item><item><tag/><tag/></item></rows>''',
            'b.xml': '<rows><item><tag><v>ok</v></tag></item></rows>'}
    _, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag/v'], 'join', join_delimiter='|')
    rows, _, _ = _both(tmp_path, recipe)
    assert [r['tag/v'] for r in rows] == [None, '', None, 'ok']
    assert rows[0]['Comments'] and rows[2]['Comments'] and not rows[1]['Comments']


def test_older_affected_recipe_requires_revalidation_but_can_reopen(tmp_path):
    docs = {'a.xml': '<rows><item><tag>a</tag><tag>b</tag></item></rows>',
            'b.xml': '<rows><item><tag>c</tag></item></rows>'}
    _, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag'], 'join', join_delimiter='|')
    recipe.pop('extraction_semantics')
    recipe['selected_sources'][1]['active_repeated_branches'] = []
    with pytest.raises(XmlCollectionExportError, match='source evidence changed'):
        preview_xml_collection_export(recipe)
    _, draft = reopen_xml_recipe(tmp_path, recipe=recipe)
    assert draft['selected_sources'][1]['active_repeated_branches'] == ['/rows/item/tag']
    assert [r['tag'] for r in preview_xml_collection_export(draft)['rows']] == ['a|b', 'c']


def test_singleton_namespace_alias_and_numeric_aggregate(tmp_path):
    docs = {'a.xml': '<rows xmlns:a="urn:tag"><item><a:tag>2</a:tag><a:tag>4</a:tag></item></rows>',
            'b.xml': '<rows xmlns:b="urn:tag"><item><b:tag>8</b:tag></item></rows>',
            'c.xml': '<rows><item/></rows>'}
    branch = '/rows/item/{urn:tag}tag'
    _, recipe = _recipe(tmp_path, docs, ['text:' + branch], 'aggregate', branch=branch,
                        aggregate_operation='mean')
    rows, headers, lineage = _both(tmp_path, recipe)
    assert len(headers) == 4
    col = headers[2]
    assert [r[col] for r in rows] == ['3', '8', None]
    assert lineage['main'][0]['field_ids'] == ['text:' + branch]


@pytest.mark.parametrize("previous_semantics", [None, "collection-wide-branch-rules@1"])
def test_old_checkpoint_cannot_mix_extraction_semantics(tmp_path, monkeypatch, previous_semantics):
    from ml_lab.data import xml_collection_scale as scale
    from ml_lab.data.xml_collection_provenance import _hash
    docs = {'a.xml': '<rows><item><tag>a</tag><tag>b</tag></item></rows>',
            'b.xml': '<rows><item><tag>c</tag></item></rows>'}
    _, recipe = _recipe(tmp_path, docs, ['text:/rows/item/tag'], 'join', join_delimiter='|')
    output = tmp_path / 'interrupted.csv'
    original = scale._extract_part
    def stop_on_second(path, source, validated, **kwargs):
        if source['relative_path'] == 'b.xml':
            raise RuntimeError('interrupted')
        return original(path, source, validated, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(scale, '_extract_part', stop_on_second)
        with pytest.raises(RuntimeError, match='interrupted'):
            materialize_xml_collection_scaled(recipe, output, confirm=True)
    state_path = Path(str(output) + '.c7.state.json')
    state = json.loads(state_path.read_text())
    old_recipe = dict(recipe)
    if previous_semantics is None:
        old_recipe.pop('extraction_semantics')
    else:
        old_recipe['extraction_semantics'] = previous_semantics
    state['recipe_sha256'] = _hash(old_recipe)
    state_path.write_text(json.dumps(state))
    part = output.parent / ('.' + output.name + '.c7.parts') / '000000.json'
    before = (state_path.read_bytes(), part.read_bytes())
    with pytest.raises(XmlCollectionExportError, match='Resume state does not match'):
        materialize_xml_collection_scaled(recipe, output, confirm=True, resume=True)
    assert not output.exists()
    assert (state_path.read_bytes(), part.read_bytes()) == before
