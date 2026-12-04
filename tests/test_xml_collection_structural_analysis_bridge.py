"""MANIFEST-01: XML-C5/C7 collections are record populations, not JSON structures."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.structured import StructuredContractError
from ml_lab.structured.network_information import analyze_observed_network
from ml_lab.ui.structured_workbench import read_source


def _four_xml_export(root: Path) -> Path:
    records = {
        'one.xml': '<rows><item><name>Alice</name><tag>red</tag></item></rows>',
        'two.xml': '<rows><item><name>Bob</name><tag>blue</tag></item></rows>',
        'three.xml': '<rows><item><name>Alice</name><tag>red</tag></item></rows>',
        'variant.xml': '<rows><item><name>Bob</name></item></rows>',
    }
    for name, text in records.items():
        (root / name).write_text(text, encoding='utf-8')
    inventory = inventory_xml_collection(root)
    similarity = compare_xml_collection(inventory)
    recipe = build_xml_collection_recipe(
        inventory, similarity, list(records), '/rows/item',
        ['text:/rows/item/name', 'text:/rows/item/tag'],
        allow_missing_fields=True, acknowledge_variants=True,
    )
    assert recipe['status'] == 'ready_for_collection_preview'
    # Mimics the real XML export directory and manifest the user selects.
    destination = root / 'analysis' / 'data' / 'xml_collection.csv'
    materialize_xml_collection(recipe, destination, confirm=True)
    return destination.with_suffix('.csv.collection.json')


def test_four_xml_manifest_imports_verified_aligned_rows_and_null_reasons(tmp_path):
    manifest = _four_xml_export(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    source, meta = read_source(tmp_path, relative, 'xml_collection')
    assert meta['detected_adapter'] == 'xml_collection'
    assert meta['rows'] == 4
    assert meta['variables'] == ['name', 'tag']
    assert 'aligned_observations' in meta['capabilities']
    assert source.observation_unit == 'record'
    assert source.provenance['adapter'] == 'verified-xml-collection@1'
    assert source.provenance['dataset_path'] == 'analysis/data/xml_collection.csv'
    assert len(source.nodes) == len(meta['variables']) + 1
    assert source.observations[0]['source_ref']['source_file'] == 'one.xml'
    assert source.observations[-1]['source_ref']['source_file'] == 'variant.xml'
    assert source.observations[-1]['values']['tag']['status'] == 'missing'
    assert source.observations[-1]['values']['tag']['source_reason'] == 'path_absent'
    assert any('Only 4 aligned rows' in warning for warning in meta['warnings'])
    report = analyze_observed_network(source, variables=('name', 'tag'), min_samples=2)
    assert report['support']['aligned_rows'] == 4
    assert report['support']['pairs_requested'] == 1
    assert report['pairs'][0]['support'] == 3
    pinned, _ = read_source(tmp_path, relative, 'xml_collection', meta['sha256'])
    assert pinned.object_id == source.object_id


def test_manifest_checksum_guard_and_stale_companion_rejection(tmp_path):
    manifest = _four_xml_export(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    source, meta = read_source(tmp_path, relative, 'xml_collection')
    table = manifest.with_name(manifest.name.removesuffix('.collection.json'))
    assert table.name.endswith('.csv')
    table.write_text(table.read_text() + 'more,rows,not,verified\n')
    with pytest.raises(StructuredContractError, match='checksum|changed'):
        read_source(tmp_path, relative, 'xml_collection', meta['sha256'])
    assert len(source.observations) == 4


def test_manifest_cannot_direct_import_to_outside_project(tmp_path):
    manifest = _four_xml_export(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    doc = json.loads(manifest.read_text())
    doc['main_dataset']['path'] = '/tmp/unrelated/malicious.csv'
    manifest.write_text(json.dumps(doc))
    with pytest.raises(StructuredContractError, match='sibling'):
        read_source(tmp_path, relative, 'xml_collection')


def test_xml_collection_is_not_generic_json_and_relocation_is_safe(tmp_path):
    manifest = _four_xml_export(tmp_path)
    relative = manifest.relative_to(tmp_path).as_posix()
    with pytest.raises(StructuredContractError, match='Auto|manifest'):
        read_source(tmp_path, relative, 'json')
    explicit, meta = read_source(tmp_path, relative, 'xml_collection')
    assert meta['rows'] == 4
    destination = tmp_path / 'relocated'
    destination.mkdir()
    copy_manifest = destination / manifest.name
    shutil.copyfile(manifest, copy_manifest)
    shutil.copyfile(manifest.with_name(manifest.name.removesuffix('.collection.json')), destination / manifest.with_name(manifest.name.removesuffix('.collection.json')).name)
    src, meta = read_source(tmp_path, copy_manifest.relative_to(tmp_path).as_posix(), 'xml_collection')
    assert len(src.observations) == 4
    assert src.to_dict()['observations'][0]['values'] == explicit.to_dict()['observations'][0]['values']


def test_symlinked_sibling_refused(tmp_path):
    manifest = _four_xml_export(tmp_path)
    destination = tmp_path / 'bad'
    destination.mkdir()
    copied = destination / manifest.name
    shutil.copyfile(manifest, copied)
    (destination / manifest.with_name(manifest.name.removesuffix('.collection.json')).name).symlink_to(manifest.with_name(manifest.name.removesuffix('.collection.json')))
    with pytest.raises(StructuredContractError, match='symlink'):
        read_source(tmp_path, copied.relative_to(tmp_path).as_posix(), 'xml_collection')


def test_navigation_and_page_use_structural_uncertainty_label():
    root = Path(__file__).resolve().parents[1]
    template = (root/'src/ml_lab/ui/templates/ml_lab_ui/workbench_structured.html').read_text()
    navigation = (root/'src/ml_lab/ui/workbench_navigation.py').read_text()
    assert 'Structural Uncertainty' in template and 'Structural Uncertainty' in navigation
    assert 'Structured uncertainty —' not in template
    assert "('xml_collection','XML collection manifest" in template


def test_manifest_rejects_forged_null_encoding_and_count(tmp_path):
    manifest = _four_xml_export(tmp_path)
    original = json.loads(manifest.read_text())
    forged = json.loads(json.dumps(original))
    forged['main_dataset']['null_encoding']['null_token'] = 'NULL'
    manifest.write_text(json.dumps(forged))
    with pytest.raises(StructuredContractError, match='null encoding'):
        read_source(tmp_path, manifest.relative_to(tmp_path).as_posix(), 'xml_collection')
    forged['main_dataset']['null_encoding'] = original['main_dataset']['null_encoding']
    forged['main_dataset']['row_count'] = 999
    manifest.write_text(json.dumps(forged))
    with pytest.raises(StructuredContractError, match='row count'):
        read_source(tmp_path, manifest.relative_to(tmp_path).as_posix(), 'xml_collection')


def test_real_export_with_empty_tag_and_literal_null_token(tmp_path):
    # A typed NULL token appearing in XML text must not become a missing value.
    from ml_lab.data.xml_null_export import encode_value
    assert encode_value(r'\N') == r'\\N'
    assert encode_value('') == r'\E'
    assert encode_value(None) == r'\N'


def test_lossless_empty_xsi_nil_and_literal_null_token(tmp_path):
    import csv
    import hashlib
    from ml_lab.data.xml_null_export import encoding_manifest, encode_value

    table = tmp_path / 'tokens.csv'
    with table.open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['__source_file', '__source_row', 'tag', 'Comments'])
        writer.writerow(['a.xml', '1', encode_value(''), ''])
        writer.writerow(['b.xml', '1', encode_value(None), json.dumps({'tag': 'explicit_xsi_nil'})])
        writer.writerow(['c.xml', '1', encode_value(r'\N'), ''])
    manifest = tmp_path / 'tokens.csv.collection.json'
    manifest.write_text(json.dumps({
        'schema': 'ml-lab.xml-collection-materialization@1',
        'main_dataset': {
            'path': str(table), 'sha256': hashlib.sha256(table.read_bytes()).hexdigest(),
            'columns': ['__source_file', '__source_row', 'tag', 'Comments'],
            'row_count': 3, 'null_encoding': encoding_manifest(),
        },
    }))
    source, meta = read_source(tmp_path, manifest.name, 'xml_collection')
    cells = [row['values']['tag'] for row in source.observations]
    assert cells[0] == {'status': 'empty', 'value': ''}
    assert cells[1] == {'status': 'explicit_null', 'value': None, 'source_reason': 'explicit_xsi_nil'}
    assert cells[2] == {'status': 'present', 'value': r'\N'}
    assert meta['variables'] == ['tag']
