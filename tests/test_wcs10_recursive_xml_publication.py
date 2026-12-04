"""WCS-10: complete related tables, stable occurrence keys, and lossless evidence."""
import json
from pathlib import Path

import pytest

from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_export import materialize_xml_collection, preview_xml_collection_export
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_null_export import read_null_aware_collection_table
from ml_lab.data.xml_collection_provenance import provenance_path, verify_collection_event
from ml_lab.data.xml_relational_export import RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED
from ml_lab.artifacts.xml_collection_bundle import resolve_xml_collection_analysis_bundle
from ml_lab.artifacts.xml_column_mappings import resolve_xml_collection_column_mappings

ROOT = '/doc/system'
MEASURE = ROOT + '/measurements/measurement'
EVENT = MEASURE + '/event'
FLAG = ROOT + '/flag'


def fixture(project, *, explode=False, nested=False):
    source = project / 'inputs'
    source.mkdir()
    (source / 'a.xml').write_text('''<doc xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
    <system><name>A</name><measurements><measurement><quantity>1</quantity>
    <event><status>ok</status></event><event><status xsi:nil="true"/></event>
    </measurement><measurement><event><status/></event></measurement></measurements>
    <flag>x</flag><flag>y</flag></system><system><name>B</name></system></doc>''')
    (source / 'b.xml').write_text('''<doc><system><name>C</name><measurements>
    <measurement><quantity>3</quantity><event/></measurement></measurements><flag>z</flag></system></doc>''')
    inventory = inventory_xml_collection(source)
    fields = [f'text:{ROOT}/name', f'text:{MEASURE}/quantity', f'text:{EVENT}/status']
    rules = [dict(branch_canonical_path=MEASURE, strategy='separate_table', separate_table_name='measurements'),
             dict(branch_canonical_path=EVENT, strategy='separate_table', separate_table_name='events')]
    if explode or nested:
        fields.append(f'text:{FLAG}')
        rules.append(dict(branch_canonical_path=FLAG, strategy='explode_rows' if explode else 'keep_nested'))
    recipe = build_xml_collection_recipe(inventory, compare_xml_collection(inventory), ['a.xml','b.xml'], ROOT,
             fields, rules=rules, acknowledge_variants=True, allow_missing_fields=True)
    assert recipe['status'] == 'ready_for_collection_preview', recipe['blocking_reasons']
    return recipe, {p.name: p.read_bytes() for p in source.iterdir()}


def tables(output, manifest):
    mp = Path(str(output) + '.collection.json')
    return {'main': read_null_aware_collection_table(output), **{
        item['name']: read_null_aware_collection_table(item['path'], manifest=mp)
        for item in manifest['child_datasets']}}


@pytest.mark.parametrize('suffix', ['csv', 'tsv'])
def test_recursive_export_parity_and_verified_publication(tmp_path, suffix):
    recipe, original = fixture(tmp_path)
    preview = preview_xml_collection_export(recipe)
    assert len(preview['rows']) == 3
    assert len(preview['child_tables']['measurements']['sample_rows']) == 3
    assert len(preview['child_tables']['events']['sample_rows']) == 4
    assert not list(tmp_path.glob('*.csv'))
    runs = []
    for mode, exporter in [('regular', materialize_xml_collection), ('scaled', materialize_xml_collection_scaled)]:
        output = tmp_path / 'analysis' / 'data' / f'{mode}.{suffix}'
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest = exporter(recipe, output, confirm=True, artifact_project_root=tmp_path)
        data = tables(output, manifest)
        assert [len(data[n]) for n in ('main','measurements','events')] == [3,3,4]
        main = {r['name']: r[RECORD_ID] for r in data['main']}
        assert len(set(main.values())) == 3
        measurements = data['measurements']
        assert [r[PARENT_ID] for r in measurements].count(main['A']) == 2
        assert main['B'] not in {r[PARENT_ID] for r in measurements}
        assert [r[PARENT_ID] for r in measurements].count(main['C']) == 1
        assert len({r[RECORD_ID] for r in measurements}) == 3
        events = data['events']
        assert {r[PARENT_ID] for r in events} == {r[RECORD_ID] for r in measurements}
        assert sorted([r['status'] for r in events if r['status'] is not None]) == ['', 'ok']
        assert {json.loads(r['Comments'])['status'] for r in events if r['status'] is None} == {'path_absent','explicit_xsi_nil'}
        assert manifest['relationships']['children'][1]['parent_table'] == 'measurements'
        assert verify_collection_event(provenance_path(output))['status'] == 'verified'
        relative = str(output.relative_to(tmp_path)) + '.collection.json'
        bundle = resolve_xml_collection_analysis_bundle(tmp_path, primary_path=relative, inspect_sources=True)
        assert bundle.observations['relationship_status'] == 'recorded'
        assert resolve_xml_collection_column_mappings(tmp_path, primary_path=relative, inspect_sources=True).status == 'verified'
        runs.append(data)
    assert runs[0] == runs[1]
    assert preview['rows'][0][RECORD_ID] == runs[0]['main'][0][RECORD_ID]
    assert {p.name: p.read_bytes() for p in (tmp_path/'inputs').iterdir()} == original


def test_exploded_main_preserves_original_parent_keys(tmp_path):
    recipe, _ = fixture(tmp_path, explode=True)
    output = tmp_path / 'analysis/data/combined.csv'
    manifest = materialize_xml_collection(recipe, output, confirm=True)
    data = tables(output, manifest)
    rows = [r for r in data['main'] if r['name'] == 'A']
    assert len(rows) == 2
    assert rows[0][RECORD_ID] == rows[1][RECORD_ID]
    assert rows[0][OUTPUT_ID] != rows[1][OUTPUT_ID]
    assert manifest['relationships']['main']['record_key_may_repeat_in_output']
    assert {r[PARENT_ID] for r in data['measurements']} <= {r[RECORD_ID] for r in data['main']}
    assert len(data['measurements']) == 3  # not multiplied by exploded rows


def test_nested_evidence_preserves_occurrences_and_reasons(tmp_path):
    from test_iaw13b_nested_optional_fields import _recipe
    recipe = _recipe(tmp_path / 'inputs')
    output = tmp_path / 'nested.csv'
    manifest = materialize_xml_collection(recipe, output, confirm=True)
    row = tables(output, manifest)['main'][0]
    nested = json.loads(row[NESTED])[0]['occurrences']
    assert len({r['record_id'] for r in nested}) == 4
    assert [next(f for f in r['fields'] if f['field_id'].endswith('/value'))['observations'][0]['status']
            for r in nested] == ['present','path_absent','empty','explicit_xsi_nil']
    assert len(json.loads(row['tag'])) == 4


def test_relationship_manifest_tampering_is_detected(tmp_path):
    recipe, _ = fixture(tmp_path)
    output = tmp_path / 'analysis/data/all.csv'
    manifest = materialize_xml_collection(recipe, output, confirm=True)
    path = Path(str(output)+'.collection.json')
    manifest['relationships']['children'][1]['parent_table'] = 'main'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        resolve_xml_collection_analysis_bundle(tmp_path, primary_path=str(path.relative_to(tmp_path)))


def test_keep_nested_sibling_singleton_and_missing_branch(tmp_path):
    recipe, _ = fixture(tmp_path, nested=True)
    out = tmp_path / 'combined.csv'
    manifest = materialize_xml_collection(recipe, out, confirm=True)
    data = tables(out, manifest)['main']
    assert [json.loads(r['flag']) for r in data] == [[{'flag':'x'}, {'flag':'y'}], [], [{'flag':'z'}]]
    assert [len(json.loads(r[NESTED])[0]['occurrences']) for r in data] == [2,0,1]


def test_keep_nested_inside_separate_population(tmp_path):
    recipe, _ = fixture(tmp_path)
    source = tmp_path / 'inputs'
    inv = inventory_xml_collection(source)
    recipe = build_xml_collection_recipe(inv, compare_xml_collection(inv), ['a.xml','b.xml'], ROOT,
        recipe['selected_field_ids'], rules=[recipe['rules'][0], dict(branch_canonical_path=EVENT,strategy='keep_nested')],
        acknowledge_variants=True, allow_missing_fields=True)
    assert recipe['status'] == 'ready_for_collection_preview', recipe['blocking_reasons']
    out = tmp_path / 'combined.csv'
    manifest = materialize_xml_collection(recipe, out, confirm=True)
    rows = tables(out, manifest)['measurements']
    assert [json.loads(r['event']) for r in rows] == [[{'status':'ok'},{'status':None}], [{'status':''}], [{'status':None}]]
    assert len(manifest['child_datasets']) == 1
    nested = json.loads(tables(out, manifest)['main'][0][NESTED])[0]['occurrences']
    assert len(nested) == 3


def test_checkpoint_resume_preserves_recursive_rows(tmp_path, monkeypatch):
    from ml_lab.data import xml_collection_scale as scale
    recipe, _ = fixture(tmp_path)
    out = tmp_path / 'resume.csv'
    extract = scale._extract_part
    def interrupted(path, entry, *args, **kwargs):
        if entry['relative_path'] == 'b.xml':
            raise RuntimeError('interrupted')
        return extract(path, entry, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(scale, '_extract_part', interrupted)
        with pytest.raises(RuntimeError, match='interrupted'):
            scale.materialize_xml_collection_scaled(recipe, out, confirm=True)
    assert not out.exists()
    resumed = scale.materialize_xml_collection_scaled(recipe, out, confirm=True, resume=True)
    other = tmp_path / 'ordinary.csv'
    normal = materialize_xml_collection(recipe, other, confirm=True)
    assert tables(out, resumed) == tables(other, normal)
