"""WCS-11: verified WCS-10 publication -> canonical occurrence populations.

Read-only. Only producer-proven scalar mappings enter statistical projections.
Exploded output rows never multiply original parent occurrences.
"""
from collections import Counter
import json

from ml_lab.data.xml_relational_export import RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED, SCHEMA
from ml_lab.structured import HierarchicalDataset, StructuredContractError, VariableBinding
from ml_lab.structured.relational import RELATIONAL_SCHEMA
from .discovery import _root
from .xml_collection_bundle import resolve_xml_collection_analysis_bundle
from .xml_column_mappings import resolve_xml_collection_column_mappings
from .xml_hia_bridge import _original_union_source, _read_verified_main, _comments, _NULL_REASONS


def _fail(message):
    raise StructuredContractError(message)


def _cell(value, reason):
    if value is None:
        reason = reason or 'unresolved_null'
        return {'status': _NULL_REASONS[reason], 'value': None, 'source_reason': reason}
    return {'status': 'empty' if value == '' else 'present', 'value': value}


def resolve_xml_relational_dataset(root, *, primary_path=None, artifact_id=None):
    project = _root(root)
    bundle = resolve_xml_collection_analysis_bundle(project, primary_path=primary_path,
                                                     artifact_id=artifact_id, inspect_sources=True)
    obs = bundle.observations
    schema = obs['relationships']
    if schema is None:
        _fail('Legacy collection has no verified occurrence relationships; regenerate it to bind child populations.')
    if schema.get('schema') != SCHEMA or schema.get('parent_links_target_original_occurrences') is not True:
        _fail('Unsupported XML relationship schema.')
    if bundle.structure['status'] != 'verified_complete':
        _fail('Complete verified original XML hierarchy required for relational intake.')
    aid = bundle.artifact['artifact_id']
    mapping = resolve_xml_collection_column_mappings(project, primary_path=bundle.artifact['primary_path'], inspect_sources=True)
    if mapping.artifact_id != aid:
        _fail('Collection identity changed during population binding.')
    union = bundle.structure['topology']
    topology = _original_union_source(union, aid, obs['main']['path'], [])
    nodes = {n['id']: n for n in union['nodes']}
    declarations = [schema['main'], *schema['children']]
    tables = {'main': obs['main'], **{t['name']: t for t in obs['children']}}
    if (schema['main']['name'] != 'main' or schema['main']['structural_path'] != bundle.structure['record_root_canonical_path']
            or len(declarations) != len(tables) or {d['name'] for d in declarations} != set(tables)):
        _fail('Relationship declarations do not match verified tables.')
    anchors = {d['name']: d['structural_path'] for d in declarations}
    anchor_nodes = set(anchors.values())
    if len(anchor_nodes) != len(anchors) or not anchor_nodes <= set(nodes):
        _fail('Invalid population anchors in original XML topology.')
    sources = {s['source_id']: s for s in bundle.sources}
    populations, record_sources = [], {}
    for declaration in declarations:
        pid, anchor = declaration['name'], declaration['structural_path']
        table = tables[pid]
        parent = declaration.get('parent_table') if pid != 'main' else None
        if declaration['record_key'] != RECORD_ID:
            _fail('Unexpected occurrence identity column.')
        if pid != 'main':
            if (parent not in record_sources or declaration.get('parent_structural_path') != anchors.get(parent)
                    or declaration.get('parent_key') != PARENT_ID or declaration.get('coverage') != 'complete'
                    or declaration.get('cardinality') != 'one_to_many'):
                _fail('Invalid immediate-parent relationship declaration.')
            ancestor = nodes[anchor]['parent_id']
            while ancestor in nodes and ancestor not in anchor_nodes:
                ancestor = nodes[ancestor]['parent_id']
            if ancestor != anchors[parent]:
                _fail('Declared parent is not the immediate containing population.')
        # Exact lineage, one node and field per column, and no intervening
        # repeated element below the population anchor. Do not infer from names.
        candidates = []
        for m in mapping.mappings:
            if (m['table_path'] != table['path'] or m['strategy'] != ('direct' if pid == 'main' else 'separate_table')
                    or len(m['field_ids']) != 1 or len(m['node_ids']) != 1):
                continue
            if pid != 'main' and m['repeated_branch_canonical_path'] != anchor:
                continue
            node = m['node_ids'][0]
            current = node
            while current != anchor and current in nodes and not nodes[current]['repeated_in']:
                current = nodes[current]['parent_id']
            if current == anchor:
                candidates.append(m)
        counts = Counter(m['node_ids'][0] for m in candidates)
        bindings = [VariableBinding(m['column'], tuple(m['node_ids']), 'scalar_only').to_dict()
                    for m in candidates if counts[m['node_ids'][0]] == 1]
        variables = [b['variable_id'] for b in bindings]
        rows = _read_verified_main(project, table)
        records, ids, outputs = {}, {}, set()
        reserved = {'Comments', '__source_file', '__source_row', '__parent_record', RECORD_ID, OUTPUT_ID, PARENT_ID, NESTED}
        for row in rows:
            rid, source = row.get(RECORD_ID), row.get('__source_file')
            parent_id = row.get(PARENT_ID) if parent else None
            if not rid or source not in sources:
                _fail('Missing original occurrence identity or unknown source.')
            if parent and (not parent_id or record_sources[parent].get(parent_id) != source):
                _fail('Dangling or cross-source parent occurrence reference.')
            reasons = _comments(row, set(table['columns']) - reserved)
            if any(row[c] is not None for c in reasons):
                _fail('Null annotation contradicts observed value.')
            values = {c: _cell(row[c], reasons.get(c)) for c in variables}
            output = row.get(OUTPUT_ID) if pid == 'main' else rid
            if not output or output in outputs:
                _fail('Missing or duplicate physical output identity.')
            outputs.add(output)
            evidence = row.get(NESTED)
            if evidence is not None:
                try:
                    evidence = json.loads(evidence)
                except (ValueError, TypeError) as exc:
                    raise StructuredContractError('Invalid nested occurrence evidence.') from exc
                if not isinstance(evidence, list):
                    _fail('Invalid nested occurrence evidence.')
            if rid in records:
                old = records[rid]
                if (pid != 'main' or not declaration['record_key_may_repeat_in_output'] or ids[rid] != source
                        or old['values'] != values or old['metadata']['nested_occurrences'] != evidence):
                    _fail('Duplicate or inconsistent original occurrence identity.')
                old['metadata']['output_ids'].append(output)
            else:
                ids[rid] = source
                records[rid] = {'observation_id': rid, 'parent_record_id': parent_id, 'values': values,
                    'source_ref': {'table': table['path'], 'source_file': source},
                    'metadata': {'output_ids': [output], 'nested_occurrences': evidence}}
        if pid == 'main':
            actual = Counter(ids.values())
            if any(actual[s] != entry['root_record_count'] for s, entry in sources.items()):
                _fail('Original occurrence count differs from reviewed source coverage.')
        record_sources[pid] = ids
        populations.append({'population_id': pid, 'anchor_node_id': anchor, 'observation_unit': 'record',
            'variables': variables, 'bindings': bindings,
            'parent': {'population_id': parent, 'min_children': 0, 'max_children': None} if parent else None,
            'coverage': {'default': 'complete', 'by_parent': {}}, 'records': list(records.values()),
            'provenance': {'table_path': table['path'], 'table_sha256': table['sha256'],
                'physical_rows': table['row_count'], 'occurrence_unit': declaration['observation_unit'],
                'excluded_columns': [c for c in table['columns'] if c not in reserved and c not in variables],
                'coverage_basis': 'verified WCS-10 producer declaration', 'row_independence_verified': False}})
    return HierarchicalDataset.from_dict({'schema': RELATIONAL_SCHEMA, 'structure': topology.to_dict(),
        'populations': populations, 'provenance': {'artifact_id': aid, 'primary_path': bundle.artifact['primary_path'],
        'origin': 'verified_xml_relational_publication', 'row_independence_verified': False}})
