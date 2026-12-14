"""ML-COL-05: full scientific coverage with explicit optional budgets."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ml_lab import data
from ml_lab.application import execute_task
from ml_lab.cli import main
from ml_lab.data.provenance import persist_transformation_provenance
from ml_lab.data.xml_typed_materialize import materialize_typed_xml_records
from ml_lab.data.xml_typed_representation import build_typed_recipe


def test_xml_identifier_evidence_includes_late_duplicates(tmp_path):
    source = tmp_path / 'ids.xml'
    source.write_text('<root>' + ''.join(f'<row id="{i}"><id>{i}</id></row>' for i in range(10000))
                      + '<row id="0"><id>0</id></row>' * 1000 + '</root>')
    original = source.read_bytes()
    artifact = data.inspect_xml_structure(source)
    profiles = {p.path: p for p in artifact.element_profiles}
    attribute = profiles['/root/row'].attributes[0]
    text = profiles['/root/row/id']
    assert attribute.sampled_value_count == text.text_sampled_value_count == 11000
    assert attribute.distinct_sample_count == text.text_distinct_sample_count == 10000
    assert not attribute.likely_identifier and not text.likely_identifier_text
    sampled = data.inspect_xml_structure(source, max_attribute_value_samples=10000,
                                         max_text_value_samples=10000)
    profiles = {p.path: p for p in sampled.element_profiles}
    assert profiles['/root/row'].attributes[0].likely_identifier
    assert profiles['/root/row/id'].likely_identifier_text
    assert source.read_bytes() == original
    with pytest.raises(data.XmlSafetyError, match='limit'):
        data.inspect_xml_structure(source, max_elements=100)


def test_inventory_retains_all_candidates_and_more_than_80_sources(tmp_path):
    branches = ''.join(f'<p{i}><v>1</v></p{i}><p{i}><v>2</v></p{i}>' for i in range(14))
    source = tmp_path / 'branches.xml'
    source.write_text('<root>' + branches + '</root>')
    for i in range(80):
        (tmp_path / f's{i:02d}.xml').write_text('<root><row>1</row></root>')
    inventory = data.inventory_xml_collection(tmp_path)
    assert len(inventory.files) == 81
    entry = next(e for e in inventory.files if e.relative_path == source.name)
    expected = data.inspect_xml_structure(source).record_candidates
    assert len(expected) > 10
    assert entry.record_candidates == tuple(c.to_record() for c in expected)
    with pytest.raises(ValueError, match='file limit'):
        data.inventory_xml_collection(tmp_path, max_files=80)


def test_explicit_null_preview_larger_than_old_ceiling(tmp_path):
    source = tmp_path / 'rows.xml'
    source.write_text('<root>' + '<row><v>ok</v></row>' * 502 + '<row><v/></row></root>')
    art = data.inspect_xml_structure(source)
    inventory = data.catalog_xml_null_fields({'source': art}, '/root/row')
    default = data.preview_xml_null_provenance(source, art, inventory, 'source')
    assert default['truncated'] and default['preview_record_count'] == 50
    full = data.preview_xml_null_provenance(source, art, inventory, 'source', max_records=503)
    assert not full['truncated'] and full['preview_record_count'] == 503
    assert full['records'][-1]['cells'][0]['observations'][0]['value'] == ''


def test_legacy_draft_no_edit_count_or_cell_length_ceiling(tmp_path):
    source = tmp_path / 'source.csv'
    source.write_text('number,label\n' + ''.join(f'{i},old\n' for i in range(5001)))
    original = source.read_bytes()
    long_value = 'x' * 200_000
    edits = [{'row': i, 'column': 1, 'value': 'new' if i < 5001 else long_value}
             for i in range(1, 5002)]
    result = data.commit_matrix_draft(source, output_root=tmp_path / 'derived',
                                     expected_sha256=data.inspect_file(source).sha256, edits=edits)
    assert result['changed_cells'] == 5001
    with Path(result['path']).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5001 and rows[-1]['label'] == long_value
    assert all(r['label'] == 'new' for r in rows[:-1])
    assert source.read_bytes() == original
    with pytest.raises(data.MatrixDraftError):
        data.commit_matrix_draft(source, output_root=tmp_path / 'derived',
                                 expected_sha256=data.inspect_file(source).sha256,
                                 edits=[{'row': 1, 'column': 1, 'value': 'bad\x00text'}])


def test_lineage_complete_by_default_including_application_and_cli(tmp_path, capsys):
    raw = tmp_path / 'raw.csv'
    raw.write_text('number,label\n2,A\n3,B\n')
    previous = raw
    event_ids = []
    for i in range(102):
        current = tmp_path / f'd{i}.csv'
        current.write_bytes(raw.read_bytes())
        event = persist_transformation_provenance(source_path=previous, derived_path=current,
                                                  recipe={'step': i}, operations=[])
        event_ids.append(event['event_id'])
        previous = current
    result = execute_task('data.lineage', {'path': str(previous)})['result']
    assert result['chain_valid'] and result['authoritative']
    assert result['event_count'] == 102 and result['root']['path'] == str(raw)
    assert [event['event_id'] for event in result['events']] == event_ids
    assert main(['data', 'lineage', str(previous)]) == 0
    assert 'events=102 valid=True' in capsys.readouterr().out
    limited = data.trace_lineage(previous, max_depth=100)
    assert limited['event_count'] == 100 and not limited['chain_valid']
    # Removing an explicitly linked sidecar cannot turn a partial lineage into a valid root.
    data.provenance_sidecar_path(tmp_path / 'd100.csv').unlink()
    broken = data.trace_lineage(previous)
    assert not broken['chain_valid'] and not broken['authoritative']
    assert any('parent provenance sidecar is missing' in w for w in broken['warnings'])


def test_lineage_cycle_detection_remains_active(tmp_path):
    raw = tmp_path / 'raw.csv'
    raw.write_text('number,label\n2,A\n3,B\n')
    derived = tmp_path / 'derived.csv'
    derived.write_bytes(raw.read_bytes())
    event = persist_transformation_provenance(source_path=raw, derived_path=derived,
                                              recipe={}, operations=[])
    event['source'] = event['derived']
    event['parent'] = {'event_id': event['event_id'], 'provenance_path': str(data.provenance_sidecar_path(derived))}
    data.provenance_sidecar_path(derived).write_text(json.dumps(event))
    result = data.trace_lineage(derived)
    assert not result['chain_valid'] and any('cycle' in w for w in result['warnings'])


def test_typed_materialization_exceeds_old_record_and_byte_limits(tmp_path):
    source = tmp_path / 'large.xml'
    # Small individual records, but more than 32 MiB in the complete artifact.
    value = 'x' * 7000
    with source.open('w', encoding='utf-8') as stream:
        stream.write('<root>')
        for _ in range(5001):
            stream.write(f'<row><v>{value}</v></row>')
        stream.write('</root>')
    art = data.inspect_xml_structure(source)
    recipe = build_typed_recipe(record_root_canonical_path='/root/row', variables={'/root/row/v': 'scalar'})
    result = materialize_typed_xml_records(tmp_path / 'project', source, art, recipe)
    assert result['record_count'] == 5001
    assert (tmp_path / 'project' / result['relative_records_path']).stat().st_size > 32 * 1024 * 1024


def test_regular_and_checkpointed_export_exceed_old_per_source_limit(tmp_path):
    from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    (inputs / 'a.xml').write_text('<root>' + ''.join(f'<row><v>{i}</v></row>' for i in range(10001)) + '</root>')
    (inputs / 'b.xml').write_text('<root><row><v>tail</v></row></root>')
    inventory = data.inventory_xml_collection(inputs)
    recipe = build_xml_collection_recipe(inventory, data.compare_xml_collection(inventory),
        ['a.xml', 'b.xml'], '/root/row', ['text:/root/row/v'], acknowledge_variants=True)
    before = {p.name: p.read_bytes() for p in inputs.iterdir()}
    regular, scaled = tmp_path / 'regular.csv', tmp_path / 'scaled.csv'
    for output, export in [(regular, materialize_xml_collection), (scaled, materialize_xml_collection_scaled)]:
        manifest = export(recipe, output, confirm=True)
        assert manifest['main_dataset']['row_count'] == 10002
    assert regular.read_bytes() == scaled.read_bytes()
    assert {p.name: p.read_bytes() for p in inputs.iterdir()} == before


def test_transform_catalog_uses_complete_profile(tmp_path):
    pytest.importorskip('flask')
    from ml_lab.ui.blueprint import _transform_column_catalog
    source = tmp_path / 'late.csv'
    source.write_text('number,state\n' + ''.join(f'{i},constant\n' for i in range(5000)) + '5000,other\n')
    result = {c['name']: c for c in _transform_column_catalog(str(source))}
    assert result['number']['unique_count'] == 5001
    assert result['state']['unique_count'] == 2 and not result['state']['constant']
