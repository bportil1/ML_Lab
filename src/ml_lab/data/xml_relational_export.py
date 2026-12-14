"""WCS-10: shared collection producer for explicit occurrence relationships.

No table joins. IDs identify a reviewed source revision and occurrence address,
not the position of a row in the consolidated CSV.
"""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET

from .types import XmlPreviewColumn, XmlPreviewTable, XmlTabularPreview
from .xml_preview import (_canonical_parts, _column, _unique_name,
                          _scalar_from_element, _descendants_at_path,
                          _relative_element_parts,
                          preview_xml_tabularization, XmlPreviewError, REASONS)
from .xml_selection import build_xml_record_selection
from .xml_null_provenance import XSI_NIL
from .xml_typed_records import _matches

RECORD_ID = '__source_record_id'
PARENT_ID = '__source_parent_id'
OUTPUT_ID = '__source_output_id'
NESTED = '__source_nested_occurrences'
METADATA = frozenset({RECORD_ID, PARENT_ID, OUTPUT_ID, NESTED})
SCHEMA = 'ml-lab.xml-collection-relationships@1'


def _under(path, parent):
    return path == parent or path.startswith(parent.rstrip('/') + '/')


def _options(rule):
    return rule.get('options') if isinstance(rule.get('options'), dict) else rule


def relationship_schema(recipe):
    root = recipe['record_root_canonical_path']
    rules = recipe['rules']
    separate = {r['branch_canonical_path']: r for r in rules if r['strategy'] == 'separate_table'}
    nested = [r['branch_canonical_path'] for r in rules if r['strategy'] == 'keep_nested']
    if not separate and not nested:
        return None
    # A separate population nested under a reduced branch cannot have a unique
    # immediate occurrence parent in the reduced output. Do not silently drop it.
    for path in separate:
        if any(r['strategy'] != 'separate_table' and _under(path, r['branch_canonical_path']) for r in rules):
            raise XmlPreviewError('Separate table below a reduced repeated branch requires Separate table on its repeated ancestors')
    for r in rules:
        if r['strategy'] not in {'separate_table', 'keep_nested'} and any(_under(r['branch_canonical_path'], p) for p in separate):
            raise XmlPreviewError('Mixed repeated rules inside a Separate table population are not yet supported; use Separate table on descendant repeated branches')
    populations = []
    names = {'main'}
    for path, rule in sorted(separate.items(), key=lambda item: (len(_canonical_parts(item[0])), item[0])):
        parent = max((p for p in separate if p != path and _under(path, p)), key=len, default=root)
        name = str(_options(rule).get('separate_table_name') or path[len(root):].strip('/').replace('/', '_'))
        if not name or name in names:
            raise XmlPreviewError('Separate table names must be unique across the collection: ' + name)
        names.add(name)
        populations.append({'name': name, 'structural_path': path, 'parent_structural_path': parent,
                            'record_key': RECORD_ID, 'parent_key': PARENT_ID, 'observation_unit': 'xml_branch_occurrence',
                            'coverage': 'complete', 'cardinality': 'one_to_many'})
    by_path = {p['structural_path']: p['name'] for p in populations}
    by_path[root] = 'main'
    for p in populations:
        p['parent_table'] = by_path[p['parent_structural_path']]
    return {'schema': SCHEMA, 'main': {'name': 'main', 'structural_path': root,
            'record_key': RECORD_ID, 'output_row_key': OUTPUT_ID, 'observation_unit': 'xml_record_root_occurrence',
            'record_key_may_repeat_in_output': any(r['strategy'] == 'explode_rows' for r in rules)},
            'children': populations, 'nested_occurrence_paths': nested,
            'nested_evidence_column': NESTED if nested else None,
            'legacy_parent_record_semantics': 'original_record_root_ordinal_not_immediate_parent_key',
            'id_policy': 'sha256_source_relative_path_revision_and_occurrence_address',
            'parent_links_target_original_occurrences': True, 'row_independence_assumed': False}


def _id(entry, address):
    data = [entry['relative_path'], entry['source_fingerprint'], address]
    return 'xml:sha256:' + hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def main_metadata(schema):
    return [RECORD_ID, OUTPUT_ID, *([NESTED] if schema['nested_evidence_column'] else [])] if schema else []


def _nested_columns(recipe, schema):
    """Normalize top-level Keep nested columns using collection-wide field IDs.

    A singleton or absent branch in an individual source still has the same
    nested column schema as a repeated branch in another reviewed source.
    """
    root = schema['main']['structural_path']
    separate = [p['structural_path'] for p in schema['children']]
    rules = recipe['rules']
    displays = {f['field_id']: f['relative_path'] for f in recipe['field_alignment']}
    groups = {}
    for branch in schema['nested_occurrence_paths']:
        if any(r['branch_canonical_path'] != branch and r['strategy'] != 'separate_table'
               and _under(branch, r['branch_canonical_path']) for r in rules):
            continue  # already contained/reduced by an outer non-relational rule
        owner = max((p for p in separate if _under(branch, p)), key=len, default=root)
        fields = [f for f in recipe['null_alignment']['fields']
                  if _under(f['source_element_canonical_path'], branch)]
        if not fields:
            continue
        depth = len(_canonical_parts(branch)) - len(_canonical_parts(root))
        owner_depth = len(_canonical_parts(owner)) - len(_canonical_parts(root))
        name = '/'.join(displays[fields[0]['field_id']].split('/')[owner_depth:depth])
        used = set()
        labels = {}
        for field in fields:
            parts = displays[field['field_id']].split('/')
            label = '/'.join(parts[depth:]) or parts[-1]
            labels[field['field_id']] = _unique_name(label, used)
        column = XmlPreviewColumn(name=name, source_field_ids=tuple(f['field_id'] for f in fields),
            source_relative_paths=tuple(displays[f['field_id']] for f in fields),
            source_element_canonical_paths=tuple(dict.fromkeys(f['source_element_canonical_path'] for f in fields)),
            strategy='keep_nested', repeated_branch_canonical_path=branch)
        groups.setdefault(owner, []).append((branch, column, fields, labels))
    return groups


def _nested_values(element, owner, group):
    branch, column, fields, labels = group
    branch_parts = _canonical_parts(branch)
    result = []
    for node, _ in _matches(element, branch_parts, _canonical_parts(owner)):
        item = {}
        for field in fields:
            values = []
            for match, _ in _matches(node, _canonical_parts(field['source_element_canonical_path']), branch_parts):
                if field['kind'] == 'attribute':
                    value = match.attrib.get(field['attribute_qname'])
                elif match.attrib.get(XSI_NIL, '').strip().lower() in {'true', '1'}:
                    value = None
                else:
                    value = (match.text or '').strip()
                values.append(value)
            item[labels[field['field_id']]] = values[0] if len(values) == 1 else values if values else None
        result.append(item)
    return column.name, result


def _nested_evidence(record, entry, recipe, schema, root, root_index):
    """Record original occurrence evidence independently of reduced cell values."""
    result = []
    root_parts = _canonical_parts(root)
    fields = recipe['null_alignment']['fields']
    for branch in schema['nested_occurrence_paths']:
        branch_parts = _canonical_parts(branch)
        items = []
        for node, offsets in _matches(record, branch_parts, root_parts):
            address = [[root, root_index], *[list(pair) for pair in zip(branch_parts[len(root_parts):], offsets[1:])]]
            cells = []
            for field in fields:
                field_path = field['source_element_canonical_path']
                if not _under(field_path, branch):
                    continue
                matches = _matches(node, _canonical_parts(field_path), branch_parts)
                observations = []
                for element, relative in matches:
                    if field['kind'] == 'attribute':
                        value = element.attrib.get(field['attribute_qname'])
                        reason = 'attribute_absent' if value is None else None
                    else:
                        reason = 'explicit_xsi_nil' if element.attrib.get(XSI_NIL, '').strip().lower() in {'true', '1'} else None
                        value = None if reason else (element.text or '').strip()
                    observations.append({'relative_occurrence_address': list(relative[1:]),
                        'status': reason or ('empty' if value == '' else 'present')})
                if not observations:
                    observations.append({'relative_occurrence_address': None, 'status': 'path_absent'})
                cells.append({'field_id': field['field_id'], 'observations': observations})
            items.append({'record_id': _id(entry, address), 'occurrence_address': address, 'fields': cells})
        result.append({'structural_path': branch, 'occurrences': items})
    return result


def _cell(element, field, path):
    matches = _descendants_at_path(element, _relative_element_parts(field, path))
    if not matches:
        return None, 'path_absent'
    values = [_scalar_from_element(e, field, preserve_empty_elements=True) for e in matches]
    if len(values) > 1:
        raise XmlPreviewError('Repeated child value has no declared Separate table population: ' + field.field_id)
    if values[0] is None:
        return None, 'attribute_absent' if field.kind == 'attribute' else 'explicit_xsi_nil'
    return values[0], None


def extract_relational_source(path, artifact, entry, recipe, *, preview=False):
    """Return the same preview contract as the existing extractor for C5/C7."""
    schema = relationship_schema(recipe)
    if schema is None:
        raise ValueError('No occurrence relationship schema')
    root = schema['main']['structural_path']
    children = schema['children']
    separate_paths = [p['structural_path'] for p in children]
    selected = entry['present_field_ids']
    nested_groups = _nested_columns(recipe, schema)
    nested_field_ids = {fid for groups in nested_groups.values() for _, column, _, _ in groups
                        for fid in column.source_field_ids}
    fields = {f.field_id: f for f in build_xml_record_selection(artifact, root, include_empty_leaf_fields=True).fields}
    owned = {p: [] for p in [root, *separate_paths]}
    for fid in selected:
        if fid in nested_field_ids:
            continue
        field = fields[fid]
        owner = max((p for p in separate_paths if _under(field.source_element_canonical_path, p)), key=len, default=root)
        owned[owner].append(field)
    main_ids = [f.field_id for f in owned[root]]
    main_rules = [r for r in recipe['rules'] if
                  any(_under(f.source_element_canonical_path, r['branch_canonical_path']) for f in owned[root])]
    limit = 25 if preview else None
    if main_ids:
        main = preview_xml_tabularization(path, artifact, root, main_ids, rules=main_rules,
                    max_rows=limit, max_child_rows=None, max_output_rows=1000 if preview else None,
                    preserve_empty_elements=True, include_empty_leaf_fields=True, include_record_index=True,
                    declared_repeated_paths=[r['branch_canonical_path'] for r in main_rules],
                    include_occurrence_null_reasons=True)
        main_rows = [dict(r) for r in main.main_table.rows]
        main_columns = main.main_table.columns
        warnings = main.warnings
        signature = main.preview_signature
        truncated = main.main_table.truncated
    else:
        count = entry['record_root_occurrences']
        main_rows = [{'__source_record_index': i} for i in range(1, min(count, limit or count) + 1)]
        main_columns, warnings, signature = (), (), 'no_main_selected_fields'
        truncated = preview and count > len(main_rows)
    main_nested = nested_groups.get(root, ())
    if set(c.name for c in main_columns) & {g[1].name for g in main_nested}:
        raise XmlPreviewError('Nested branch column name conflicts with a main-table column')
    main_columns = (*main_columns, *(g[1] for g in main_nested))
    root_ids = set()
    main_by_index = {}
    for output_index, row in enumerate(main_rows, 1):
        index = row.pop('__source_record_index')
        row[RECORD_ID] = _id(entry, [[root, index]])
        row[OUTPUT_ID] = _id(entry, [[root, index], ['output_row', output_index]])
        root_ids.add(index)
        main_by_index.setdefault(index, []).append(row)
    by_parent = {}
    columns, rows, names = {}, {}, {}
    for p in children:
        branch = p['structural_path']
        by_parent.setdefault(p['parent_structural_path'], []).append(p)
        columns[branch] = [XmlPreviewColumn(name='__parent_record', strategy='link')]
        used = {'__parent_record', *METADATA, REASONS, '__source_file', '__source_row', 'Comments'}
        names[branch] = {}
        # Use the original display name of each branch in this source, so
        # namespace aliases align via canonical field IDs rather than labels.
        profile = next((v for v in artifact.element_profiles if v.canonical_path == branch), None)
        root_profile = next(v for v in artifact.element_profiles if v.canonical_path == root)
        relative = profile.path.removeprefix(root_profile.path.rstrip('/') + '/') if profile else ''
        for field in owned[branch]:
            name = _unique_name(field.relative_path.removeprefix(relative + '/') if field.relative_path != relative else field.name, used)
            names[branch][field.field_id] = name
            columns[branch].append(_column(name, [field], strategy='separate_table', branch=branch))
        groups = nested_groups.get(branch, ())
        if used & {g[1].name for g in groups}:
            raise XmlPreviewError('Nested branch column name conflicts with a child-table column')
        columns[branch].extend(g[1] for g in groups)
        rows[branch] = []
    # Parse once, iterate actual immediate population parents (no recursion,
    # joins, Cartesian products, or per-source repetition classification).
    stack = []
    index = 0
    with path.open('rb') as stream:
        for event, element in ET.iterparse(stream, events=('start', 'end')):
            if event == 'start':
                stack.append(str(element.tag))
                continue
            if tuple(stack) == _canonical_parts(root):
                index += 1
                if index in root_ids:
                    for output in main_by_index[index]:
                        output.update(_nested_values(element, root, g) for g in main_nested)
                    if schema['nested_evidence_column']:
                        evidence = _nested_evidence(element, entry, recipe, schema, root, index)
                        for output in main_by_index[index]:
                            output[NESTED] = evidence
                    pending = [(root, element, [[root, index]])]
                    while pending:
                        parent_path, parent, address = pending.pop()
                        parent_id = _id(entry, address)
                        next_pending = []
                        for population in by_parent.get(parent_path, ()):
                            branch = population['structural_path']
                            for node, offsets in _matches(parent, _canonical_parts(branch), _canonical_parts(parent_path)):
                                # Address uses every intervening XML element, not
                                # just selected population boundaries.
                                child_address = [*address, *[list(pair) for pair in zip(
                                    _canonical_parts(branch)[len(_canonical_parts(parent_path)):], offsets[1:])]]
                                child_id = _id(entry, child_address)
                                row = {'__parent_record': index, RECORD_ID: child_id, PARENT_ID: parent_id, REASONS: {}}
                                for field in owned[branch]:
                                    value, reason = _cell(node, field, branch)
                                    row[names[branch][field.field_id]] = value
                                    if reason:
                                        row[REASONS][field.field_id] = reason
                                row.update(_nested_values(node, branch, g) for g in nested_groups.get(branch, ()))
                                if not preview or len(rows[branch]) < 100:
                                    rows[branch].append(row)
                                    next_pending.append((branch, node, child_address))
                        # LIFO traversal must visit earlier parent occurrences first.
                        pending.extend(reversed(next_pending))
                element.clear()
                if preview and index >= (limit or index):
                    break
            stack.pop()
    if not preview and (index != entry['record_root_occurrences'] or len(root_ids) != index):
        raise XmlPreviewError('Original record population does not match reviewed source coverage')
    tables = tuple(XmlPreviewTable(p['name'], 'child', tuple(columns[p['structural_path']]),
                    tuple(rows[p['structural_path']]), len(rows[p['structural_path']]),
                    truncated=preview and len(rows[p['structural_path']]) >= 100) for p in children)
    return XmlTabularPreview(artifact.source_fingerprint, signature, root, root, tuple(selected),
              XmlPreviewTable('main', 'main', main_columns, tuple(main_rows), len(main_rows), truncated=truncated), tables, warnings)
