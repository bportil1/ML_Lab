"""HDM-12: offline cross-sprint acceptance using source-authorized local fixtures.

These do not exercise a running PAH host or Flask routes; do not substitute these
results for live workspace, HTTP, or installed-module acceptance.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_lab.data.hierarchical_publication import (
    browse_published_hierarchical_artifact,
    publish_hierarchical_portable,
    publish_owned_hierarchical_selection,
    read_published_hierarchical_artifact,
)
from ml_lab.data.matrix_owner import MatrixSourceChanged
from ml_lab.data.xml_linked_datamatrix import browse_xml_linked_datamatrix
from ml_lab.data.xml_linked_index import indexed_xml_linked_datamatrix
from pah_shared import validate_hierarchical_portable, validate_linked_extraction
from test_hdm08_projection import extracted, plan
from test_hdm10_xml_linked_datamatrix import build


def test_json_cell_navigation_projection_save_reopen_and_revision_boundary(tmp_path):
    source, artifact = extracted(tmp_path)
    original = source.read_bytes()
    # A derived matrix is an explicit projection: preserve selection and column order.
    projection = plan(artifact, ['attribute6', 'attribute3'],
                      [{'index': 3}, {'index': 0}])
    receipt = publish_owned_hierarchical_selection(
        source, artifact, project_root=tmp_path, kind='projection',
        plan=projection, header_mode='present', companion_format='tsv', nested='json')
    assert receipt['published'] and not receipt['registered']
    assert receipt['columns'] == ['attribute6', 'attribute3']
    saved = read_published_hierarchical_artifact(receipt['path'], project_root=tmp_path)
    assert validate_hierarchical_portable(saved['bundle']) == saved['bundle']
    matrix = browse_published_hierarchical_artifact(
        receipt['path'], {'mode': 'projection_materialize'}, project_root=tmp_path)
    assert len(matrix['rows']) == 2
    assert [row['label'] for row in matrix['rows']] == ['3', '0']
    assert [col['key'] for col in matrix['columns']] == ['attribute6', 'attribute3']
    column = matrix['columns'][0]
    row = matrix['rows'][0]
    nested = browse_published_hierarchical_artifact(
        receipt['path'], {
            'mode': 'projection_browse', 'root_index': row['root_index'],
            'row_segment': row['segment'], 'column_key': column['key'],
            'browse': {'mode': 'open', 'source': matrix['source'],
                       'row_id': row['id'], 'column_id': column['id']},
        }, project_root=tmp_path)
    assert nested['json_kind'] == 'array'
    assert json.loads(nested['original_text']) == ['TEST passed.']
    assert source.read_bytes() == original

    # A detached saved bundle remains available even after the source changes;
    # a new owner-authorized extraction must reject the now-stale identity.
    source.write_bytes(original + b'new,[],changed\n')
    assert browse_published_hierarchical_artifact(
        receipt['path'], {'mode': 'projection_materialize'}, project_root=tmp_path) == matrix
    with pytest.raises(MatrixSourceChanged):
        publish_owned_hierarchical_selection(
            source, artifact, project_root=tmp_path, kind='projection',
            plan=projection, header_mode='present')


def test_xml_linked_navigation_stream_export_project_save_reopen(tmp_path):
    manifest, source_files, _ = build(tmp_path, explode=True)
    manifest_before = manifest.read_bytes()
    overview = browse_xml_linked_datamatrix(manifest, {'mode': 'overview', 'limit': 1})
    root = overview['items'][0]['node_id']
    source = overview['source']
    children = browse_xml_linked_datamatrix(
        manifest, {'mode': 'children', 'source': source, 'parent_node_id': root, 'limit': 1})
    assert children['total'] == 2
    detached = browse_xml_linked_datamatrix(
        manifest, {'mode': 'extract', 'source': source, 'node_id': root})
    validated = validate_linked_extraction(detached)
    assert len(validated['nodes']) == 6
    assert validated['nodes'][0]['row_count'] == 2  # exploded rows, one occurrence
    with indexed_xml_linked_datamatrix(manifest, strict_hash=True) as index:
        streamed = json.loads(b''.join(index.iter_extraction_json(root)))
    assert validate_linked_extraction(streamed) == validated

    portable = browse_xml_linked_datamatrix(
        manifest, {'mode': 'portable_extract', 'source': source, 'node_id': root})
    assert validate_hierarchical_portable(portable) == portable
    receipt = publish_hierarchical_portable(portable, project_root=tmp_path)
    opened = read_published_hierarchical_artifact(receipt['path'], project_root=tmp_path)
    assert opened['bundle'] == portable
    assert manifest.read_bytes() == manifest_before
    assert {p.name: p.read_bytes() for p in (tmp_path/'inputs').iterdir()} == source_files


def test_xml_foreign_workspace_revision_is_not_accepted(tmp_path):
    first = tmp_path / 'workspace_one'
    second = tmp_path / 'workspace_two'
    first.mkdir()
    second.mkdir()
    manifest_one, _, _ = build(first)
    manifest_two, _, _ = build(second)
    one = browse_xml_linked_datamatrix(manifest_one, {'mode': 'overview', 'limit': 1})
    two = browse_xml_linked_datamatrix(manifest_two, {'mode': 'overview', 'limit': 1})
    assert one['source']['artifact_id'] != two['source']['artifact_id']
    with pytest.raises(ValueError, match='Stale|foreign'):
        browse_xml_linked_datamatrix(
            manifest_two, {'mode': 'extract', 'source': one['source'],
                           'node_id': two['items'][0]['node_id']})
