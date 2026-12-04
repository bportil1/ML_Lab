"""IAW-06: verified XML collection -> source hierarchy + aligned HIA observations.

Never manufacture a tree from CSV headers. The only hierarchy comes from the
complete checksum-verified union of original XML structures (IAW-04). The only
node/column links come from producer lineage or verified legacy replay (IAW-05).

This adapter is an explicit, read-only consumer: it does not publish datasets,
assume rows are independent, join child tables, compute statistics, or modify
existing artifacts. IAW-07/08 will supply artifact-browser and UI handoffs.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import stat
from typing import Any

from ml_lab.data.xml_null_export import (
    COMMENTS, EMPTY_TOKEN, encoding_manifest, decode_value,
)
from ml_lab.structured.bindings import (
    ObservationBindingPlan, ObservationBindingResult, VariableBinding,
    bind_observations, source_sha256,
)
from ml_lab.structured.branch_uncertainty import binding_sha256
from ml_lab.structured.contracts import CONTRACT_SCHEMA
from ml_lab.structured.hierarchical_contracts import HierarchicalAnalysisRequest, HierarchicalScope
from ml_lab.structured.hierarchical_index import (
    HierarchyIndex, build_hierarchy_index, inspect_hierarchical_selection,
)
from ml_lab.structured.object import StructuredObject

from .discovery import _project_file, _root
from .xml_collection_bundle import resolve_xml_collection_analysis_bundle
from .xml_column_mappings import resolve_xml_collection_column_mappings

BRIDGE_SCHEMA = 'ml-lab.xml-collection-hia-bridge@1'
_NULL_REASONS = {
    'path_absent': 'missing',
    'attribute_absent': 'missing',
    'explicit_xsi_nil': 'explicit_null',
    'unresolved_null': 'unknown',
}


class XMLCollectionHIABridgeError(ValueError):
    """An otherwise verified collection cannot safely be bound to HIA."""


@dataclass(frozen=True, slots=True)
class XMLCollectionHIABridge:
    """Ephemeral verified scientific view, never a new stored artifact.

    ``source`` contains the original XML union and (if requested and eligible)
    decoded aligned main-table observations. Child tables remain a separate
    population; the explicit inventory includes them but no implicit join is
    performed. ``binding`` uses existing SU-05 source-pinned contracts.
    """

    artifact_id: str
    status: str
    source: StructuredObject | None
    hierarchy: HierarchyIndex | None
    binding: ObservationBindingResult | None
    binding_plan: ObservationBindingPlan | None
    structural_status: str
    mapping_status: str
    main_table_path: str
    main_row_count: int
    node_column_mappings: tuple[dict[str, Any], ...]
    excluded_mappings: tuple[dict[str, Any], ...]
    child_tables: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary without duplicating potentially large raw records."""
        return {
            'schema': BRIDGE_SCHEMA, 'artifact_id': self.artifact_id,
            'status': self.status, 'structural_status': self.structural_status,
            'mapping_status': self.mapping_status,
            'source_digest': source_sha256(self.source) if self.source else None,
            'binding_digest': binding_sha256(self.binding) if self.binding else None,
            'source_node_count': self.hierarchy.node_count if self.hierarchy else None,
            'source_edge_count': self.hierarchy.edge_count if self.hierarchy else None,
            'level_policy': self.hierarchy.level_policy if self.hierarchy else None,
            'levels': [{'depth': i, 'node_count': len(nodes)}
                       for i, nodes in enumerate(self.hierarchy.levels)] if self.hierarchy else [],
            'main_table_path': self.main_table_path,
            'main_row_count': self.main_row_count,
            'aligned_rows': len(self.binding.rows) if self.binding else 0,
            'node_column_mappings': list(self.node_column_mappings),
            'excluded_mappings': list(self.excluded_mappings),
            'child_tables': list(self.child_tables),
            'warnings': list(self.warnings),
            'source_topology_is_statistical_dependence': False,
            'observation_independence_verified': False,
            'statistical_estimates_computed': False,
        }

    def inspect_scope(self, scope: HierarchicalScope) -> dict[str, Any]:
        """Resolve an HIA selection with the exact source and SU-05 fingerprints."""
        if self.source is None or self.hierarchy is None:
            raise XMLCollectionHIABridgeError('verified original XML topology is unavailable')
        metrics = {
            'node': ('node_structure', 'node_descriptive'),
            'branch': ('branch_structure', 'branch_joint_entropy'),
            'level': ('level_joint_entropy',),
            'network': ('network_structure', 'network_information'),
        }
        if not isinstance(scope, HierarchicalScope):
            raise XMLCollectionHIABridgeError('scope must be a validated HIA scope')
        request = HierarchicalAnalysisRequest(
            source_digest=source_sha256(self.source),
            scope=scope, metrics=metrics[scope.kind],
            binding_digest=binding_sha256(self.binding) if self.binding else None,
            level_policy=self.hierarchy.level_policy if scope.kind == 'level' else 'none',
        )
        return inspect_hierarchical_selection(
            self.source, request, self.binding, index=self.hierarchy,
        )


def _original_union_source(union: dict[str, Any], artifact_id: str,
                           main_table_path: str, observations: list[dict[str, Any]]) -> StructuredObject:
    """Project IAW-04 *verified* tree/forest into validated HIA-02 topology."""
    originals = union['nodes']
    known_ids = {node['id'] for node in originals}
    if not originals or len(known_ids) != len(originals):
        raise XMLCollectionHIABridgeError('original XML union has no unique structural nodes')
    roots = sum(node['parent_id'] is None for node in originals)
    if not roots:
        raise XMLCollectionHIABridgeError('original XML union contains no root')
    nodes = [{
        'id': node['id'], 'kind': 'xml_' + node['kind'],
        'label': node['id'],
        'attributes': {
            'source_count': node['source_count'],
            'total_occurrences': node['total_occurrences'],
            'missing_source_count': node['missing_source_count'],
        },
        'source_ref': {'kind': 'verified_xml_collection_union', 'artifact_id': artifact_id},
    } for node in originals]
    edges = []
    for node in originals:
        parent = node['parent_id']
        if parent is not None:
            if parent not in known_ids:
                raise XMLCollectionHIABridgeError('verified XML union has missing parent')
            # Hash the complete pair: original IDs may contain separators such
            # as '/', ':' and '@', and must never be guessed or truncated.
            token = json.dumps([parent, node['id']], ensure_ascii=False, separators=(',', ':'))
            edge_id = 'xml-edge:sha256:' + hashlib.sha256(token.encode('utf-8')).hexdigest()
            edges.append({'id': edge_id, 'kind': 'xml_structural_parent',
                          'source_id': parent, 'target_id': node['id']})
    return StructuredObject.from_dict({
        'schema': CONTRACT_SCHEMA,
        'topology': {'kind': 'tree' if roots == 1 else 'forest'},
        'nodes': nodes, 'edges': edges,
        'observation_unit': 'record', 'observations': observations,
        'provenance': {
            'origin': 'verified_original_xml_source_union',
            'artifact_id': artifact_id,
            'main_observation_table': main_table_path,
            'table_observation_unit': 'extracted_main_row',
            'row_independence_verified': False,
            'child_tables_joined': False,
        },
    })


def _read_verified_main(project: Path, table: dict[str, Any]) -> list[dict[str, str | None]]:
    """Read exactly the verified table bytes, no symlinks or stale paths.

    The published C5/C7 null format is mandatory; a plain CSV is *not* read
    with XML null-token semantics. Hashing the opened no-follow descriptor
    eliminates the discovery/read TOCTOU gap.
    """
    if table['null_encoding'] != encoding_manifest():
        raise XMLCollectionHIABridgeError('main table lacks published XML null encoding')
    path = _project_file(project, table['path'])
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise XMLCollectionHIABridgeError('main collection dataset is not a regular file')
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != table['sha256']:
        raise XMLCollectionHIABridgeError('main collection table changed since verification')
    try:
        text = raw.decode('utf-8')
        reader = csv.DictReader(io.StringIO(text, newline=''),
                                delimiter='\t' if path.suffix.lower() == '.tsv' else ',')
        if reader.fieldnames != table['columns'] or len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise XMLCollectionHIABridgeError('verified XML column header changed')
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise XMLCollectionHIABridgeError('malformed XML collection record width')
            rows.append({name: (value if name == COMMENTS else decode_value(value))
                         for name, value in row.items()})
    except (UnicodeError, csv.Error) as exc:
        raise XMLCollectionHIABridgeError('invalid published XML observation table') from exc
    if len(rows) != table['row_count']:
        raise XMLCollectionHIABridgeError('XML collection observation count differs from its manifest')
    return rows


def _comments(row: dict[str, Any], valid_columns: set[str]) -> dict[str, str]:
    raw = row.get(COMMENTS, '')
    if raw in ('', EMPTY_TOKEN):
        return {}
    if not isinstance(raw, str):
        raise XMLCollectionHIABridgeError('invalid XML Comments record')
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise XMLCollectionHIABridgeError('malformed XML missingness Comments JSON') from exc
    if (not isinstance(parsed, dict) or
            any(col not in valid_columns or reason not in _NULL_REASONS
                for col, reason in parsed.items())):
        raise XMLCollectionHIABridgeError('invalid XML missingness Comments mapping')
    return parsed


def _observations(rows: list[dict[str, str | None]], columns: tuple[str, ...]) -> tuple[list[dict[str, Any]], bool]:
    """Use only direct main-table scalar columns on the main-record cohort."""
    aligned = []
    seen_records: set[tuple[str, str]] = set()
    repeated_record_identity = False
    # Comments describes *all* exported field columns, including reduced and
    # child-shaping fields which this HIA adapter correctly leaves unbound.
    # Reject malformed reasons, but never reject valid excluded-column evidence.
    from ml_lab.data.xml_relational_export import METADATA, RECORD_ID
    valid_columns = set(rows[0]) - {COMMENTS, '__source_file', '__source_row', *METADATA} if rows else set()
    for index, row in enumerate(rows):
        source_file, source_row = row.get('__source_file'), row.get('__source_row')
        if not isinstance(source_file, str) or not source_file or not isinstance(source_row, str) or not source_row:
            raise XMLCollectionHIABridgeError('main XML row lacks exact source record provenance')
        record_id = (source_file, row.get(RECORD_ID) or source_row)
        if record_id in seen_records:
            repeated_record_identity = True
        seen_records.add(record_id)
        reasons = _comments(row, valid_columns)
        if any(row.get(column) is not None for column in reasons):
            raise XMLCollectionHIABridgeError('XML missingness Comments marks a non-null output cell')
        values = {}
        for column in columns:
            value = row[column]
            if value is None:
                reason = reasons.get(column, 'unresolved_null')
                values[column] = {'status': _NULL_REASONS[reason], 'value': None,
                                  'source_reason': reason}
            elif value == '':
                values[column] = {'status': 'empty', 'value': ''}
            else:
                # Deliberately preserve exact XML textual values. Numeric and
                # discrete-type decisions belong to estimator configuration.
                values[column] = {'status': 'present', 'value': value}
        aligned.append({
            'observation_id': 'collection-row:' + str(index + 1),
            'values': values,
            'source_ref': {'__source_file': source_file, '__source_row': source_row,
                           **({RECORD_ID: row[RECORD_ID]} if row.get(RECORD_ID) else {})},
        })
    return aligned, repeated_record_identity


def resolve_xml_collection_hia_bridge(
    project_root: str | Path, *, artifact_id: str | None = None,
    primary_path: str | None = None, include_observations: bool = True,
) -> XMLCollectionHIABridge:
    """Connect a *complete* original XML hierarchy to the verified main table.

    Explicitly invoked; no implicit run from artifact discovery. If original
    XML topology is partial or unavailable, return an honest status and
    mapping inventory, but never invent source levels from CSV headers.
    Only producer-proven direct/main scalar columns can auto-bind. Child
    tables, transforms, merged identities, and repeated/exploded main records
    remain visible but unbound pending an explicit study policy.
    """
    if type(include_observations) is not bool:
        raise XMLCollectionHIABridgeError('include_observations must be boolean')
    project = _root(project_root)
    bundle = resolve_xml_collection_analysis_bundle(
        project, artifact_id=artifact_id, primary_path=primary_path, inspect_sources=True,
    )
    mapping = resolve_xml_collection_column_mappings(
        project, artifact_id=artifact_id, primary_path=primary_path, inspect_sources=True,
    )
    artifact_id = bundle.artifact['artifact_id']
    if mapping.artifact_id != artifact_id:
        raise XMLCollectionHIABridgeError('collection mapping and source artifact identities differ')
    main = bundle.observations['main']
    all_mappings = list(mapping.mappings)
    children = tuple({
        'table_path': child['path'], 'table_name': child['name'],
        'row_count': child['row_count'], 'observation_unit': 'extracted_child_row',
        'joined_to_main': False,
    } for child in bundle.observations['children'])
    excluded: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for item in all_mappings:
        if (item['table_role'] != 'main' or item['strategy'] != 'direct' or
                not item['atomic_direct_binding'] or len(item['node_ids']) != 1 or
                len(item['field_ids']) != 1):
            reason = 'child_population_not_joined' if item['table_role'] == 'child' else 'transformed_or_nonatomic_strategy'
            excluded.append({'table_path': item['table_path'], 'column': item['column'],
                             'node_ids': list(item['node_ids']), 'reason': reason})
        else:
            candidates.append(item)
    main_exploded = any(item['table_role'] == 'main' and item['strategy'] == 'explode_rows'
                        for item in all_mappings)
    counts: dict[str, int] = {}
    for item in candidates:
        node = item['node_ids'][0]
        counts[node] = counts.get(node, 0) + 1
    union = bundle.structure['topology']
    repeated_below_root: set[str] = set()
    if union is not None:
        by_id = {node['id']: node for node in union['nodes']}
        root_id = bundle.structure['record_root_canonical_path']
        for node_id in by_id:
            ancestor = node_id
            # A record root that repeats across records is the declared
            # observation unit. Repeats *below* it are not atomic scalars.
            while ancestor in by_id and ancestor != root_id:
                parent = by_id[ancestor]
                if parent['repeated_in']:
                    repeated_below_root.add(node_id)
                    break
                ancestor = parent['parent_id']
                if ancestor is None:
                    break
    eligible = []
    for item in candidates:
        node_id = item['node_ids'][0]
        if counts[node_id] != 1:
            reason = 'multiple_columns_for_same_source_node'
        elif node_id in repeated_below_root:
            reason = 'repeated_source_node_requires_occurrence_policy'
        else:
            eligible.append(item)
            continue
        excluded.append({'table_path': item['table_path'], 'column': item['column'],
                         'node_ids': list(item['node_ids']), 'reason': reason})
    eligible.sort(key=lambda item: (item['node_ids'][0], item['column']))
    excluded.sort(key=lambda item: (item['table_path'], item['column']))
    warnings = list(bundle.warnings) + list(mapping.warnings)
    if children:
        warnings.append('Child-table rows are separate populations and are not joined to main records')
    if bundle.structure['status'] != 'verified_complete' or bundle.structure['topology'] is None:
        warnings.append('Original XML structure not fully checksum-verified; structural levels unavailable')
        return XMLCollectionHIABridge(
            artifact_id, 'topology_unavailable', None, None, None, None,
            bundle.structure['status'], mapping.status, main['path'], main['row_count'],
            tuple(eligible), tuple(excluded), children, tuple(warnings),
        )
    union = bundle.structure['topology']
    if not include_observations:
        status = 'structure_only'
        source = _original_union_source(union, artifact_id, main['path'], [])
        return XMLCollectionHIABridge(
            artifact_id, status, source, build_hierarchy_index(source), None, None,
            bundle.structure['status'], mapping.status, main['path'], main['row_count'],
            tuple(eligible), tuple(excluded), children, tuple(warnings),
        )
    if not eligible:
        warnings.append('No unambiguous producer-proven direct main-table observations are eligible')
        source = _original_union_source(union, artifact_id, main['path'], [])
        return XMLCollectionHIABridge(
            artifact_id, 'no_atomic_bindings', source, build_hierarchy_index(source), None, None,
            bundle.structure['status'], mapping.status, main['path'], main['row_count'],
            tuple(eligible), tuple(excluded), children, tuple(warnings),
        )
    rows = _read_verified_main(project, main)
    aligned, repeated = _observations(rows, tuple(item['column'] for item in eligible))
    if main_exploded:
        warnings.append('Producer declared exploded main rows; explicit observation-unit policy required before HIA binding')
    if repeated:
        warnings.append('Duplicate original source-record IDs: main-table exploded or repeated rows are not independent observations')
    if main_exploded or repeated:
        aligned = []  # fail closed; do not bind a potentially inflated cohort
    source = _original_union_source(union, artifact_id, main['path'], aligned)
    hierarchy = build_hierarchy_index(source)
    if not aligned:
        return XMLCollectionHIABridge(
            artifact_id, 'repeated_main_records' if repeated else 'row_shaping_requires_policy' if main_exploded else 'no_observations',
            source, hierarchy, None, None,
            bundle.structure['status'], mapping.status, main['path'], main['row_count'],
            tuple(eligible), tuple(excluded), children, tuple(warnings),
        )
    plan = ObservationBindingPlan(
        source_digest=source_sha256(source), observation_unit='record',
        variables=tuple(VariableBinding(item['column'], tuple(item['node_ids']))
                        for item in eligible),
    )
    binding = bind_observations(source, plan)
    warnings.append('Main-table rows are aligned; independence and causal relationships are not established')
    return XMLCollectionHIABridge(
        artifact_id, 'ready', source, hierarchy, binding, plan,
        bundle.structure['status'], mapping.status, main['path'], main['row_count'],
        tuple(eligible), tuple(excluded), children, tuple(warnings),
    )
