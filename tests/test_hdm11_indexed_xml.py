"""HDM-11 producer-verified disk index and streamed download regressions."""
from pathlib import Path
import json
import pytest

from ml_lab.data.xml_linked_index import (indexed_xml_linked_datamatrix,
                                           indexed_xml_population_inventory)
from ml_lab.data.xml_linked_datamatrix import browse_xml_linked_datamatrix
from pah_shared import validate_linked_extraction
from test_hdm10_xml_linked_datamatrix import build


def test_indexed_xml_inventory_parity_and_stream(tmp_path, monkeypatch):
    from ml_lab.data import xml_population_matrix
    manifest, original, published = build(tmp_path, explode=True)
    inventory = xml_population_matrix.collection_population_inventory(manifest)
    indexed = indexed_xml_population_inventory(manifest)
    assert indexed == inventory
    # The new hot path must not invoke the eager XML table reader.
    monkeypatch.setattr('ml_lab.data.xml_null_export.read_null_aware_collection_table',
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('eager reader called')))
    first = browse_xml_linked_datamatrix(manifest, {'mode': 'overview', 'limit': 1})
    with indexed_xml_linked_datamatrix(manifest, strict_hash=True) as index:
        root = first['items'][0]['node_id']
        stream = b''.join(index.iter_extraction_json(root))
        verified = validate_linked_extraction(json.loads(stream))
        assert len(verified['nodes']) == 6
        assert index.node(root)['row_count'] == 2
    assert browse_xml_linked_datamatrix(manifest, {'mode': 'children', 'source': first['source'],
        'parent_node_id': root, 'limit': 1})['total'] == 2
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()} == original


def test_changed_source_invalidates_cache_and_stale_binding(tmp_path):
    manifest, _, published = build(tmp_path)
    first = browse_xml_linked_datamatrix(manifest, {'mode': 'overview'})
    original_index = None
    with indexed_xml_linked_datamatrix(manifest) as index:
        original_index = index
    target = Path(published['child_datasets'][0]['path'])
    target.write_bytes(target.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='checksum|encoding|changed|invalid'):
        browse_xml_linked_datamatrix(manifest, {'mode': 'overview'})
    with pytest.raises((ValueError, OSError)):
        indexed_xml_population_inventory(manifest)


def test_duplicate_parent_link_cannot_bypass_streaming_validator(tmp_path):
    manifest, _, _ = build(tmp_path)
    with indexed_xml_linked_datamatrix(manifest) as index:
        node_id = index.children()['items'][0]['node_id']
        with pytest.raises(ValueError,match='Unknown'):
            list(index.iter_extraction_json('bad'))
        assert json.loads(b''.join(index.iter_extraction_json(node_id)))['selected_root_id'] == node_id


def test_cache_is_scoped_to_manifest_and_safe_across_worker_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from ml_lab.data.xml_linked_index import indexed_xml_linked_datamatrix
    (tmp_path/'workspace_a').mkdir()
    (tmp_path/'workspace_b').mkdir()
    left, _, _ = build(tmp_path/'workspace_a')
    right, _, _ = build(tmp_path/'workspace_b')
    def open_one(manifest):
        with indexed_xml_linked_datamatrix(manifest) as index:
            return index.source, index.children(limit=1)
    # The cache may build on one worker and be reused on another.
    with ThreadPoolExecutor(max_workers=2) as pool:
        left_data, right_data = list(pool.map(open_one, [left, right]))
        second_left = pool.submit(open_one, left).result()
    assert left_data[0]['artifact_id'] != right_data[0]['artifact_id']
    assert left_data == second_left
    assert left_data[1]['items'][0]['node_id'] != right_data[1]['items'][0]['node_id']
