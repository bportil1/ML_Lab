"""Verified collection population navigation; no joins or new data store."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .xml_collection_provenance import make_collection_event, provenance_path
from .xml_null_export import read_null_aware_collection_table, verify_null_aware_collection_table
from .xml_relational_export import RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED, SCHEMA

POPULATION_METADATA = frozenset({RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED,
                                 '__source_file', '__source_row', '__parent_record', 'Comments'})
LINK_COLUMNS = frozenset({RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED, '__source_file', '__source_row', '__parent_record'})


def discover_collection_manifest(path: str | Path) -> Path | None:
    """Find a declared local population without scanning unrelated directories.

    The exporters name child tables ``<main stem>__<population>.<suffix>``.
    Consider only those possible sibling manifest names; a prefix is never
    sufficient to establish membership. The caller must verify the binding
    before decoding values. A damaged candidate fails closed.
    """
    target = Path(path).expanduser().absolute()
    direct = target.with_suffix(target.suffix + '.collection.json')
    candidates = [direct]
    stem = target.stem
    for i in range(len(stem) - 1):
        if stem[i:i + 2] == '__' and i:
            candidates.append(target.with_name(stem[:i] + target.suffix + '.collection.json'))
    matches = []
    for candidate in candidates:
        if not candidate.exists() and not candidate.is_symlink():
            continue
        if candidate.is_symlink() or candidate.resolve() != candidate or not candidate.is_file():
            raise ValueError('Collection manifest must be a regular local sibling file')
        try:
            doc = json.loads(candidate.read_bytes())
            if (not isinstance(doc, dict) or doc.get('schema') != 'ml-lab.xml-collection-materialization@1'
                    or not isinstance(doc.get('main_dataset'), dict)
                    or not isinstance(doc.get('child_datasets'), list)):
                raise ValueError('Invalid collection manifest structure')
            members = [doc['main_dataset'], *doc['child_datasets']]
            if any(not isinstance(member, dict) for member in members):
                raise ValueError('Invalid collection member declaration')
        except (UnicodeError, ValueError, TypeError) as exc:
            raise ValueError(f'Invalid candidate collection manifest: {candidate.name}') from exc
        declared = [member for member in members if member.get('path') == str(target)]
        if len(declared) > 1 or (candidate == direct and (declared != [doc['main_dataset']])):
            raise ValueError('Invalid direct or duplicate collection membership')
        if declared:
            matches.append(candidate)
    if len(matches) > 1:
        raise ValueError('Conflicting collection manifest bindings')
    return matches[0] if matches else None


def population_declaration(manifest, table):
    """Find the producer-declared population for exactly one verified table."""
    relationships = manifest.get('relationships')
    if relationships is None:
        return None
    if (not isinstance(relationships, dict) or relationships.get('schema') != SCHEMA or
            relationships.get('parent_links_target_original_occurrences') is not True):
        raise ValueError('Unsupported collection population relationship schema')
    name = 'main' if table == manifest['main_dataset'] else table['name']
    declarations = [relationships['main'], *relationships['children']]
    matches = [p for p in declarations if p['name'] == name]
    if len(matches) != 1 or matches[0].get('record_key') != RECORD_ID:
        raise ValueError('Invalid collection population declaration')
    declaration = matches[0]
    if name == 'main':
        if declaration.get('output_row_key') != OUTPUT_ID:
            raise ValueError('Invalid main population output identity')
    elif declaration.get('parent_key') != PARENT_ID or not declaration.get('parent_table'):
        raise ValueError('Invalid child population parent identity')
    return declaration


def verify_population_manifest(path, manifest):
    """Verify C6 metadata binding without reloading original sources or tables."""
    path = Path(path).absolute()
    main = Path(manifest['main_dataset']['path'])
    if main.with_suffix(main.suffix + '.collection.json') != path or path.resolve() != path:
        raise ValueError('Collection manifest does not match its main table')
    event_path = provenance_path(main)
    if event_path.is_symlink() or not event_path.is_file():
        raise ValueError('Collection provenance is unavailable')
    event_raw = event_path.read_bytes()
    # C6 pins the recipe, output schemas, canonical field mappings and relationships.
    if json.loads(event_raw) != make_collection_event(manifest):
        raise ValueError('Collection manifest differs from its recorded provenance')
    return event_path, event_raw


def validate_population_origin(origin, row_ids):
    """Validate retained origin metadata, without claiming external authenticity."""
    if (not isinstance(origin, dict) or not isinstance(origin.get('population'), dict)
            or not isinstance(origin.get('links'), list) or not isinstance(origin.get('link_column_ids'), list)
            or not isinstance(origin.get('manifest_path'), str)
            or not isinstance(origin.get('manifest_sha256'), str)
            or len(origin['manifest_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in origin['manifest_sha256'])):
        raise ValueError('Invalid matrix XML population origin')
    ids = origin['link_column_ids']
    if any(not isinstance(c, str) or not c for c in ids) or len(ids) != len(set(ids)):
        raise ValueError('Invalid matrix XML link column identities')
    links = origin['links']
    population = origin['population']
    if (not isinstance(population.get('name'), str) or not population['name']
            or not isinstance(population.get('structural_path'), str)):
        raise ValueError('Invalid matrix XML population declaration')
    for link in links:
        if (not isinstance(link, dict) or not all(isinstance(link.get(k), str) and link[k]
                for k in ('row_id', 'record_id', 'source_file'))
                or (population['name'] != 'main' and (not isinstance(link.get('parent_record_id'), str)
                    or not link['parent_record_id']))):
            raise ValueError('Invalid matrix XML occurrence origin')
    if [link['row_id'] for link in links] != row_ids:
        raise ValueError('Matrix XML occurrence origin differs from exported rows')


def collection_population_inventory(manifest_path):
    """List the exact published tables and verify their recorded occurrence links.

    Only sibling outputs of the explicitly selected manifest are followed.
    Source XML is not reopened; scientific topology verification is still the
    responsibility of the existing relational/Structural Uncertainty intake.
    """
    path = Path(manifest_path).absolute()
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError('Collection manifest must be a regular local file')
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get('schema') != 'ml-lab.xml-collection-materialization@1':
        raise ValueError('Unrecognized XML collection manifest')
    main = manifest['main_dataset']
    event_path, event_raw = verify_population_manifest(path, manifest)
    tables = [main, *manifest['child_datasets']]
    names = ['main', *(t['name'] for t in tables[1:])]
    if len(names) != len(set(names)) or len({t['path'] for t in tables}) != len(tables):
        raise ValueError('Duplicate collection population identity')
    records, items = {}, []
    sources = {s['relative_path'] for s in manifest['sources']}
    for name, table in zip(names, tables):
        target = Path(table['path'])
        if (target.parent != path.parent or target.resolve() != target or target.is_symlink()):
            raise ValueError('Collection population is not a regular sibling table')
        rows = read_null_aware_collection_table(target, manifest=path)
        if verify_null_aware_collection_table(target, manifest=path) != table:
            raise ValueError('Collection table changed during population inspection')
        declaration = population_declaration(manifest, table)
        parent = declaration.get('parent_table') if declaration else None
        if declaration:
            if parent and parent not in records:
                raise ValueError('Invalid immediate parent population')
            ids, outputs = {}, set()
            for row in rows:
                record, source = row.get(RECORD_ID), row.get('__source_file')
                output = row.get(OUTPUT_ID) if name == 'main' else record
                if not record or source not in sources or not output or output in outputs:
                    raise ValueError('Invalid or duplicate collection occurrence identity')
                if record in ids and (name != 'main' or not declaration.get('record_key_may_repeat_in_output') or ids[record] != source):
                    raise ValueError('Duplicate collection record identity')
                if parent and records[parent].get(row.get(PARENT_ID)) != source:
                    raise ValueError('Dangling or cross-source parent occurrence')
                ids[record] = source
                outputs.add(output)
            records[name] = ids
        items.append({'name': name, 'path': str(target), 'row_count': len(rows),
                      'parent_table': parent, 'structural_path': declaration.get('structural_path') if declaration else None,
                      'relationship_status': 'verified_links' if declaration else 'legacy_unverified'})
    if path.read_bytes() != raw or event_path.read_bytes() != event_raw:
        raise ValueError('Collection metadata changed during population inspection')
    return {'manifest_path': str(path), 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'populations': items}
