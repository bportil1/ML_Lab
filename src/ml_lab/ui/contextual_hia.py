"""WCS-13: derive exact, single-population HIA scopes from original nodes.

No implicit manual bindings, joins, reductions, independence or new estimators.
"""
from collections import Counter

from ml_lab.structured import (
    StructuredContractError, build_hierarchy_index, source_sha256,
    atomic_node_statistics, analyze_neighbor_relationships,
    analyze_hierarchical_branch, analyze_hierarchical_level,
    analyze_hierarchical_conditional_level, analyze_hierarchical_network_accounting,
)

SCOPES = ('atomic', 'neighbors', 'branch', 'level', 'conditional_level', 'network')


def contextual_analysis(source, metadata, *, node_id, scope, min_samples=2):
    """Return scope evidence and an existing HIA report (or explicit unavailability).

    All mappings come from the freshly loaded, population-specific adapter.
    The caller supplies no node-to-column assignments or observation rows.
    """
    if not isinstance(scope, str) or scope not in SCOPES:
        raise StructuredContractError('Unknown contextual analysis scope.')
    if type(min_samples) is not int or min_samples < 2:
        raise StructuredContractError('Minimum complete rows must be an integer of at least two.')
    if not isinstance(node_id, str) or node_id not in {n['id'] for n in source.nodes}:
        raise StructuredContractError('Select an original source node.')
    population = next((p for p in metadata.get('populations', [])
                       if p['id'] == metadata.get('population_id')), None)
    context = {'scope': scope, 'node_id': node_id, 'source_digest': source_sha256(source),
               'population_id': metadata.get('population_id'), 'observation_unit': source.observation_unit,
               'aligned_rows': len(source.observations), 'level': None,
               'population_records': population['records'] if population else None,
               'population_coverage': population['coverage'] if population else None,
               'mapping_declared': 'verified_mappings' in metadata,
               'scope_node_ids': [], 'mappings': [], 'preceding_mappings': [], 'preceding_node_ids': [],
               'unmapped_node_ids': [], 'status': 'unavailable', 'reason': None,
               'occurrence_policy': 'preserve', 'missing_policy': 'complete_case',
               'min_samples': min_samples, 'min_stratum_samples': 2 if scope == 'conditional_level' else None, 'bins': None,
               'independence_assumed': False, 'cross_population': False}

    def unavailable(reason):
        context['reason'] = reason
        return {'context': context, 'report': None}

    if source.topology['kind'] not in ('tree', 'forest', 'dag'):
        return unavailable('Existing HIA estimators require a tree, forest or directed acyclic graph.')
    index = build_hierarchy_index(source)
    level = index.level_of(node_id)
    context['level'] = level
    if scope == 'atomic':
        members = (node_id,)
    elif scope == 'neighbors':
        members = (node_id, *sorted(set(index.parents_of(node_id)) | set(index.children_of(node_id))))
    elif scope == 'branch':
        if index.topology not in ('tree', 'forest'):
            return unavailable('Branch statistics require unique-parent tree or forest topology.')
        members = index.branch_ids(node_id)
    elif scope in ('level', 'conditional_level'):
        members = index.level_ids(level)
    else:
        members = tuple(n['id'] for n in source.nodes)
    context['scope_node_ids'] = list(members)
    if scope == 'conditional_level':
        context['preceding_node_ids'] = list(index.prior_level_ids(level))
    if 'verified_mappings' not in metadata:
        context['unmapped_node_ids'] = list(members)
        return unavailable('No verified column bindings. Use the explicit mapping inspectors below.')
    by_node = {}
    observed = set(source.observations[0]['values']) if source.observations else set()
    for mapping in metadata['verified_mappings']:
        n, v = mapping['node_id'], mapping['variable_id']
        if v in observed:
            by_node.setdefault(n, set()).add(v)

    def assignments(ids):
        # Never select one of several possible columns by arbitrary ordering.
        return [{'node_id': n, 'variable_id': v} for n in ids for v in sorted(by_node.get(n, ()))]

    mappings = assignments(members)
    preceding = assignments(context['preceding_node_ids'])
    context['mappings'] = mappings
    context['preceding_mappings'] = preceding
    context['unmapped_node_ids'] = [n for n in members if n not in by_node]
    if not source.observations:
        return unavailable('No aligned observation rows in this population; occurrence evidence is separate.')
    if not mappings:
        return unavailable('No eligible observed variables in this scope of the selected population.')
    all_mappings = mappings + preceding
    if (any(n > 1 for n in Counter(m['node_id'] for m in all_mappings).values()) or
            any(n > 1 for n in Counter(m['variable_id'] for m in all_mappings).values())):
        return unavailable('Ambiguous one-to-one mappings; use the explicit mapping inspectors below.')
    common = {'occurrence_policy': 'preserve', 'min_samples': min_samples}
    if scope in ('atomic', 'neighbors'):
        center = next((m for m in mappings if m['node_id'] == node_id), None)
        if center is None:
            return unavailable('Selected node has no eligible observed column in this population. Use branch or level statistics.')
        if scope == 'atomic':
            report = atomic_node_statistics(source, **center, **common)
        else:
            neighbors = [m for m in mappings if m['node_id'] != node_id]
            if not neighbors:
                return unavailable('No directly adjacent observed nodes in this population. Siblings are not direct neighbors; use level statistics.')
            report = analyze_neighbor_relationships(source, **center, neighbors=neighbors, **common)
    elif scope == 'branch':
        report = analyze_hierarchical_branch(source, branch_root_id=node_id, mappings=mappings, **common)
    elif scope == 'level':
        report = analyze_hierarchical_level(source, level=level, mappings=mappings, **common)
    elif scope == 'conditional_level':
        if not preceding:
            return unavailable('No eligible observed variables at earlier levels in this population.')
        report = analyze_hierarchical_conditional_level(source, level=level, mappings=mappings,
                                                        preceding_mappings=preceding, **common)
    else:
        report = analyze_hierarchical_network_accounting(source, mappings=mappings, **common)
    context['status'] = 'computed'
    return {'context': context, 'report': report}
