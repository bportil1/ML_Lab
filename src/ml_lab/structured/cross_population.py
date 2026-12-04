"""WCS-14: empirical information over explicitly linked occurrence populations.

All probability distributions are descriptive, conditional on the stated cohort.
No independence, imputation, implicit sibling alignment, or row replication is used.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from .contracts import StructuredContractError
from .relational import HierarchicalDataset
from .information import _categorical

CROSS_POPULATION_SCHEMA = 'ml-lab.hia-cross-population-information@1'


def _fail(message):
    raise StructuredContractError(message)


def _path(dataset, ancestor, descendant):
    if not isinstance(ancestor, str) or not isinstance(descendant, str) or ancestor == descendant:
        _fail('Select distinct ancestor and descendant populations.')
    by_id = {p['population_id']:p for p in dataset.populations}
    if ancestor not in by_id or descendant not in by_id:
        _fail('Unknown ancestor or descendant population.')
    path = [by_id[descendant]]
    while path[-1]['population_id'] != ancestor:
        relation = path[-1]['parent']
        if relation is None:
            _fail('Only explicit ancestor/descendant paths are supported; sibling populations require a separate verified record alignment.')
        path.append(by_id[relation['population_id']])
    return list(reversed(path))


def _refs(raw, populations, label):
    if not isinstance(raw, list):
        _fail(f'{label}: select a list of qualified variables.')
    result = []
    for ref in raw:
        if not isinstance(ref, dict) or set(ref) != {'population_id', 'variable_id'}:
            _fail(f'{label}: exact population and variable identities required.')
        pid, vid = ref['population_id'], ref['variable_id']
        if not isinstance(pid, str) or not isinstance(vid, str) or pid not in populations:
            _fail(f'{label}: variable outside the selected ancestry path.')
        bindings = [b for b in populations[pid]['bindings'] if b['variable_id'] == vid]
        if len(bindings) != 1 or bindings[0]['merged_sources'] or len(bindings[0]['node_ids']) != 1:
            _fail(f'{label}: variable requires an exact single-node declared binding.')
        result.append((pid, vid))
    if len(result) != len(set(result)):
        _fail(f'{label}: duplicate variables.')
    return result


def _encode(rows, refs, excluded):
    values = []
    valid = True
    for pid, vid in refs:
        cell = rows[pid]['values'][vid]
        state = cell['status']
        if state not in ('present', 'empty'):
            excluded[(pid, vid, state)] += 1
            valid = False
            continue
        if state == 'empty':
            values.append(('state', 'empty'))
        else:
            # Same categorical domain as existing HIA. Do not turn floats or
            # arrays into arbitrary categories, or silently drop such values.
            values.append(_categorical(cell['value'], f'{pid}/{vid}'))
    return tuple(values) if valid else None


def _entropy(counts, mass):
    return max(0., -math.fsum((v / mass) * math.log2(v / mass) for v in counts.values() if v))


def _information(rows, min_samples, *, weighting):
    """Rows are (ancestor ID, X, Y, Z); support is not an effective sample size."""
    counts = Counter(row[0] for row in rows)
    support = {'complete_rows': len(rows), 'represented_ancestors': len(counts),
               'minimum_complete_rows': min_samples,
               'minimum_represented_ancestors': min_samples if weighting == 'ancestor_equal' else None}
    # Stratum supports are diagnostic only; the empirical estimator does not
    # suppress singleton strata or claim statistical significance.
    strata = defaultdict(lambda: [0, set()])
    for aid, _, _, z in rows:
        strata[z][0] += 1
        strata[z][1].add(aid)
    stratum_support = [{'encoded_conditioning_values': z, 'complete_rows': n,
                        'represented_ancestors': len(ids)} for z,(n,ids) in strata.items()]
    names = ('h_x_bits', 'h_y_bits', 'h_xy_bits', 'h_y_given_x_bits', 'mi_bits',
             'h_y_given_z_bits', 'h_y_given_xz_bits', 'cmi_bits')
    # A parent-weighted distribution must have sufficient parent units as well.
    if len(rows) < min_samples or (weighting == 'ancestor_equal' and len(counts) < min_samples):
        return {'status': 'insufficient_support', 'support': support, 'conditioning_strata': stratum_support, **dict.fromkeys(names)}
    mass = len(counts) if weighting == 'ancestor_equal' else len(rows)
    joint = defaultdict(float)
    for aid, x, y, z in rows:
        joint[x, y, z] += 1 / counts[aid] if weighting == 'ancestor_equal' else 1
    # All marginals use precisely the same complete-case weighted cohort.
    marginals = [defaultdict(float) for _ in range(6)]
    for (x,y,z), weight in joint.items():
        for marginal, key in zip(marginals, (x, y, (x,y), z, (x,z), (y,z))):
            marginal[key] += weight
    hx, hy, hxy, hz, hxz, hyz = [_entropy(c, mass) for c in marginals]
    hxyz = _entropy(joint, mass)
    return {'status': 'ok', 'support': support, 'conditioning_strata': stratum_support, 'h_x_bits': hx, 'h_y_bits': hy,
            'h_xy_bits': hxy, 'h_y_given_x_bits': max(0., hxy-hx),
            'mi_bits': max(0., hx+hy-hxy), 'h_y_given_z_bits': max(0., hyz-hz),
            'h_y_given_xz_bits': max(0., hxyz-hxz),
            'cmi_bits': max(0., hxz+hyz-hz-hxyz)}


def _distribution(values, minimum):
    counts = Counter(values)
    n = sum(counts.values())
    return {'status': 'ok' if n >= minimum else 'insufficient_support', 'support': n,
            'entropy_bits': _entropy(counts,n) if n >= minimum else None,
            'frequencies': [{'value': k, 'count': v} for k,v in sorted(counts.items())]}


def analyze_cross_population(dataset: HierarchicalDataset, *, ancestor, descendant,
                             mode, weighting, left, right, conditioning, min_samples=2):
    """Analyze an explicit ancestry path, never an inferred join.

    Occurrence mode: equal weight per ancestor with complete descendant evidence.
    Value mode: equal observed descendant weights, or equal total weight per
    ancestor among ancestors with at least one complete eligible descendant.
    Different sibling populations cannot be aligned by this contract.
    """
    if not isinstance(dataset, HierarchicalDataset):
        _fail('A validated hierarchical dataset is required.')
    if type(min_samples) is not int or min_samples < 2:
        _fail('Minimum support must be an integer of at least two.')
    if mode not in ('occurrence', 'ancestor_descendant', 'descendant_dependence'):
        _fail('Unknown cross-population analysis mode.')
    if weighting not in ('ancestor_equal', 'descendant_equal'):
        _fail('Select an explicit weighting policy.')
    path = _path(dataset, ancestor, descendant)
    pops = {p['population_id']: p for p in path}
    xrefs, yrefs, zrefs = (_refs(raw,pops,label) for raw,label in
                          ((left,'Left variables'),(right,'Right variables'),(conditioning,'Conditioning variables')))
    all_refs = xrefs+yrefs+zrefs
    if len(set(all_refs)) != len(all_refs):
        _fail('Left, right and conditioning variables must be disjoint.')
    if mode == 'occurrence':
        if weighting != 'ancestor_equal' or yrefs or zrefs or any(p != ancestor for p,_ in xrefs):
            _fail('Occurrence analysis uses equal ancestor weight and optional ancestor variables only.')
    else:
        left_population = ancestor if mode == 'ancestor_descendant' else descendant
        if not xrefs or not yrefs or any(p != left_population for p,_ in xrefs) or any(p != descendant for p,_ in yrefs):
            _fail('Select left and right variables from the declared analysis populations.')
    # Build indexes once. Traverse explicit immediate-parent references; no
    # sibling pairing or cross product. Track completeness for every ancestor.
    links = []
    for p in path[1:]:
        by_parent = defaultdict(list)
        for r in p['records']:
            by_parent[r['parent_record_id']].append(r)
        links.append((p,by_parent))
    excluded = Counter()
    support_rows = []
    value_rows = []
    exact_counts = []
    occurrence_rows = []
    presence_rows = []
    needed = {pid for pid,_ in all_refs} if mode != 'occurrence' else set()
    for root in path[0]['records']:
        aid = root['observation_id']
        # A frontier stores only the actual linked chain; iteration avoids a
        # Python recursion ceiling for deep hierarchies.
        frontier = [(root, {ancestor:root} if ancestor in needed else {})]
        coverage = Counter()
        for p,index in links:
            pid = p['population_id']
            next_frontier = []
            for record, chain in frontier:
                rid = record['observation_id']
                state = p['coverage']['by_parent'].get(rid,p['coverage']['default'])
                coverage[state] += 1
                for child in index.get(rid, ()):
                    next_frontier.append((child, dict(chain, **{pid:child}) if pid in needed else chain))
            frontier = next_frontier
            if not frontier:
                break
        n = len(frontier)
        complete = not coverage['unknown'] and not coverage['missing']
        matched = 0
        if mode == 'occurrence':
            if complete:
                exact_counts.append(n)
                x = _encode({ancestor:root},xrefs,excluded)
                if x is not None:
                    occurrence_rows.append((aid,x,(n,),()))
                    presence_rows.append((aid,x,(int(n>0),),()))
                    matched = 1
        else:
            for _, chain in frontier:
                x,y,z = (_encode(chain,refs,excluded) for refs in (xrefs,yrefs,zrefs))
                if x is not None and y is not None and z is not None:
                    value_rows.append((aid,x,y,z))
                    matched += 1
        support_rows.append({'ancestor_record_id':aid,'observed_descendants':n,
                             'exact_descendants':n if complete else None,
                             'link_coverage_counts':dict(coverage), 'complete_case_rows':matched})
    result = {'schema': CROSS_POPULATION_SCHEMA, 'dataset_digest': dataset.digest,
              'mode': mode, 'weighting': weighting, 'ancestry_path': list(pops),
              'observation_units': {pid:p['observation_unit'] for pid,p in pops.items()},
              'population_default_coverage': {pid:p['coverage']['default'] for pid,p in pops.items()},
              'bindings': {label:[{'population_id':pid,'variable_id':vid,
                                    'node_id':next(b['node_ids'][0] for b in pops[pid]['bindings'] if b['variable_id']==vid)}
                                   for pid,vid in refs] for label,refs in [('left',xrefs),('right',yrefs),('conditioning',zrefs)]},
              'estimator': 'weighted empirical discrete plug-in', 'units': 'bits',
              'missing_policy': 'complete_case; empty strings distinct; unresolved multiple values excluded; no automatic binning',
              'independence_assumed': False, 'alignment': 'verified contract immediate-parent keys along one ancestry path',
              'cohort_policy': ('complete descendant coverage only; one row per observed ancestor' if mode == 'occurrence' else
                                'observed linked complete-case descendants; coverage may be incomplete; zero-child ancestors excluded'),
              'weighting_definition': ('equal total weight per ancestor with eligible rows; uniform within its eligible rows' if weighting == 'ancestor_equal' else 'equal weight per eligible descendant occurrence'),
              'minimum_support':min_samples,
              'conditioning_stratum_policy': 'all complete-case strata, including singletons; descriptive plug-in only',
              'ancestor_sampling_scope': 'recorded ancestors only; population coverage does not certify independent sampling',
              'excluded_cell_state_unit': 'candidate linked row (occurrence mode: exact-count ancestor)',
              'support': {'ancestor_records':len(support_rows), 'observed_descendants':sum(r['observed_descendants'] for r in support_rows),
                          'ancestors_with_exact_counts':sum(r['exact_descendants'] is not None for r in support_rows),
                          'verified_zero_descendant_ancestors':sum(r['exact_descendants']==0 for r in support_rows),
                          'ancestors_with_unknown_counts':sum(r['exact_descendants'] is None for r in support_rows),
                          'by_ancestor':support_rows,
                          'excluded_cell_states':[{'population_id':p,'variable_id':v,'state':s,'count':n} for (p,v,s),n in sorted(excluded.items())]}}
    if mode == 'occurrence':
        result['count_distribution'] = _distribution(exact_counts,min_samples)
        result['presence_distribution'] = _distribution([int(n>0) for n in exact_counts],min_samples)
        if xrefs:
            result['conditional_count_information'] = _information(occurrence_rows,min_samples,weighting=weighting)
            result['conditional_presence_information'] = _information(presence_rows,min_samples,weighting=weighting)
    else:
        result['information'] = _information(value_rows,min_samples,weighting=weighting)
        result['conditioning_scope'] = 'joint vector of explicitly selected path variables' if zrefs else 'none (CMI equals MI)'
    return result
