"""HDM-10: verified XML collection population links -> PAH_Shared DataMatrix.

This adapter consumes *only* explicitly selected, locally published XML collection
manifests and their declared sibling tables. It neither reopens the original XML
nor infers relationships from similar-looking column names or header paths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .xml_population_matrix import collection_population_inventory
from .xml_null_export import (read_null_aware_collection_table,
                              verify_null_aware_collection_table,
                              encoding_manifest, COMMENTS)
from .xml_relational_export import RECORD_ID, PARENT_ID, OUTPUT_ID, SCHEMA as XML_RELATION_SCHEMA


def _sha(value: bytes) -> str:
    return 'sha256:' + hashlib.sha256(value).hexdigest()


def open_verified_xml_linked_datamatrix(manifest_path: str | Path):
    """Reverify C6 relationships, every declared table, IDs and null encodings.

    Caller must have authorized ``manifest_path``. Avoid relying on original
    source XML paths recorded in the manifest; published tables are authoritative.
    Complete revalidation precedes each operation; owner-paged streaming follows
    in HDM-11. Nothing is written or registered.
    """
    try:
        from pah_shared import LinkedDataMatrix
    except ImportError as exc:
        raise ValueError('XML hierarchy navigation requires PAH_Shared HDM-10') from exc
    path = Path(manifest_path).absolute()
    inventory = collection_population_inventory(path)
    original_raw = path.read_bytes()
    manifest = json.loads(original_raw)
    relationships = manifest.get('relationships')
    if (not isinstance(relationships, dict) or relationships.get('schema') != XML_RELATION_SCHEMA
            or relationships.get('parent_links_target_original_occurrences') is not True):
        raise ValueError('No verified XML occurrence relationships; header paths alone cannot establish ancestry')
    source = {'owner': 'ml_lab.xml_collection',
              'artifact_id': 'xml-collection:' + hashlib.sha256(str(path).encode('utf-8')).hexdigest(),
              'revision': inventory['manifest_sha256']}
    # The inventory validator already checked C6 provenance and exact recorded
    # parent identities across all populations. Rebuild with complete source
    # metadata here; the generic index verifies links again, independently.
    definitions = []
    occurrences = []
    member_by_name = {'main': manifest['main_dataset']}
    member_by_name.update({item['name']: item for item in manifest['child_datasets']})
    declared = [relationships['main'], *relationships['children']]
    allowed_reasons = set(encoding_manifest()['reason_codes'])
    if [d['name'] for d in declared] != [p['name'] for p in inventory['populations']]:
        raise ValueError('Producer population declaration order differs from verified inventory')
    for descriptor in inventory['populations']:
        name = descriptor['name']
        declaration = next(d for d in declared if d['name'] == name)
        if descriptor['relationship_status'] != 'verified_links':
            raise ValueError('Unverified legacy XML population is not a linked hierarchy')
        table = member_by_name[name]
        if declaration.get('structural_path') != descriptor['structural_path'] or (
                declaration.get('parent_table') if name != 'main' else None) != descriptor['parent_table']:
            raise ValueError('XML population relationship declaration changed')
        definitions.append({'name': name, 'parent_table': descriptor['parent_table'],
                            'structural_path': descriptor['structural_path'],
                            'allow_repeat_rows': bool(declaration.get('record_key_may_repeat_in_output')) if name == 'main' else False})
        table_path = Path(table['path'])
        rows = read_null_aware_collection_table(table_path, manifest=path)
        if verify_null_aware_collection_table(table_path, manifest=path) != table:
            raise ValueError('XML collection table changed while loading hierarchy')
        metadata = {RECORD_ID, PARENT_ID, OUTPUT_ID, '__source_file'}
        for row in rows:
            # Comments are native, retained as original text in the row and
            # decoded separately for individual field null provenance.
            comments = row.get(COMMENTS)
            try:
                reasons = json.loads(comments) if comments else {}
            except (ValueError, TypeError) as exc:
                raise ValueError('Invalid XML Comments null-reason JSON') from exc
            cells = {key: value for key, value in row.items() if key not in metadata}
            if (not isinstance(reasons, dict) or any(not isinstance(k, str) or
                    v not in allowed_reasons or k not in cells or cells[k] is not None
                    for k, v in reasons.items())):
                raise ValueError('Invalid XML per-field null provenance')
            occurrences.append({'population': name, 'record_id': row.get(RECORD_ID),
                                'parent_record_id': row.get(PARENT_ID) if name != 'main' else None,
                                'source_file': row.get('__source_file'),
                                'output_id': row.get(OUTPUT_ID) if name == 'main' else row.get(RECORD_ID),
                                'cells': cells, 'null_reasons': reasons})
    if path.read_bytes() != original_raw:
        raise ValueError('XML collection manifest changed during hierarchy inspection')
    # Repeat producer verification at the end to reject concurrent rewrites of
    # any declared table or C6 metadata between the separate reads above.
    if collection_population_inventory(path) != inventory:
        raise ValueError('XML collection source changed during hierarchy inspection')
    return LinkedDataMatrix(source=source, populations=definitions, occurrences=occurrences)


def make_xml_linked_portable(index, node_id: str) -> dict:
    """Adapt a complete verified occurrence subtree to standard HDM-06/09 JSON.

    This is a typed *projection of the published linked DataMatrices*, not an
    assertion that exact XML byte structure can be reconstructed. The nested
    children preserve original occurrence links and source output rows.
    """
    try:
        from pah_shared import make_hierarchical_extraction, make_hierarchical_portable
    except ImportError as exc:
        raise ValueError('Standard hierarchical export requires PAH_Shared HDM-09') from exc
    linked = index.extract(node_id)
    nodes = {}
    document = None
    for entry in linked['nodes']:
        item = {'population': entry['population'], 'record_id': entry['record_id'],
                'source_file': entry['source_file'], 'structural_path': entry['structural_path'],
                'source_node_id': entry['node_id'],
                'source_parent_node_id': entry['original_parent_node_id'],
                'output_rows': entry['rows'], 'children': []}
        nodes[entry['node_id']] = item
        if entry['node_id'] == node_id:
            document = item
        else:
            nodes[entry['parent_node_id']]['children'].append(item)
    try:
        text = json.dumps(document, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f'Linked subtree requires a larger JSON serialization budget: {exc}') from exc
    selection = {'schema': 'pah-shared.hierarchical-selection@1',
                 'source': index.source,
                 'matrix_id': 'xml-linked:' + index.source['artifact_id'],
                 'cell': {'row_id': node_id, 'column_id': 'linked-subtree'},
                 'mode': 'complete_subtree',
                 'roots': [{'node_id': node_id, 'segments': []}]}
    extraction = make_hierarchical_extraction(selection,
        source_text_sha256=_sha(text.encode('utf-8')),
        roots=[{'json_text': text, 'kind': 'object',
                'label': linked['nodes'][0]['label']}])
    return make_hierarchical_portable(extraction, kind='extraction')


def browse_xml_linked_datamatrix(manifest_path: str | Path, payload: dict) -> dict:
    """Owner-authorized paging, occurrence detail and detached subtree extraction."""
    if not isinstance(payload, dict):
        raise ValueError('Expected linked hierarchy request object')
    mode = payload.get('mode')
    if mode not in ('overview', 'children', 'node', 'extract', 'portable_extract'):
        raise ValueError('Unknown linked hierarchy operation')
    from .xml_linked_index import indexed_xml_linked_datamatrix
    # A complete detached JSON result remains available for compatibility;
    # the separate HDM-11 streaming download avoids a whole-subtree response.
    strict = mode in ('extract', 'portable_extract')
    with indexed_xml_linked_datamatrix(manifest_path, strict_hash=strict) as index:
        if mode != 'overview' and payload.get('source') != index.source:
            raise ValueError('Stale or foreign XML linked hierarchy source revision')
        offset = payload.get('offset', 0)
        limit = payload.get('limit', 50)
        if mode in ('overview', 'children'):
            response = index.children(None if mode == 'overview' else payload.get('parent_node_id'),
                                      offset=offset, limit=limit)
            if mode == 'overview':
                response['populations'] = [dict(pop) for pop in index.populations.values()]
            return response
        node_id = payload.get('node_id')
        if not isinstance(node_id, str):
            raise ValueError('An exact occurrence node identity is required')
        if mode == 'node':
            return index.node(node_id, row_offset=offset, row_limit=limit)
        return make_xml_linked_portable(index, node_id) if mode == 'portable_extract' else index.extract(node_id)
