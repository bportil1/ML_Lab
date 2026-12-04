"""SU-04: source-verified StructuredObject -> PAH_Shared graph *presentation*.

Layout coordinates and display context only; no rendering, graph
interpretation, estimation or side effects live here. The underlying graph
renderer is the SU-02 PAH_Shared component.
"""
from __future__ import annotations

from collections import deque
from ml_lab.structured import StructuredContractError, StructuredObject

GRAPH_SCHEMA = 'pah-shared.graph-view@1'


def _display_groups(source: StructuredObject) -> tuple[dict[str, str], str]:
    """Display-only tiers, not inferred random-variable or causal layers."""
    kind = source.topology['kind']
    ids = [node['id'] for node in source.nodes]
    if kind not in {'tree', 'forest', 'dag'}:
        return {key: 'network' for key in ids}, 'circular'

    adjacency = {key: [] for key in ids}
    indegree = {key: 0 for key in ids}
    for edge in source.edges:
        adjacency[edge['source_id']].append(edge['target_id'])
        indegree[edge['target_id']] += 1
    depths = {key: 0 for key, count in indegree.items() if count == 0}
    queue = deque(depths)
    while queue:
        parent = queue.popleft()
        for child in adjacency[parent]:
            depths[child] = max(depths.get(child, 0), depths[parent] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(depths) != len(ids):
        raise StructuredContractError('validated hierarchy has no complete display order')
    # Preserve exact structural depth in presentation metadata. The older
    # depth-39 display clamp merged distinct deep levels, contradicting the
    # deterministic HIA-02 scope inventory. PAH_Shared pages large overviews.
    return {key: f'depth-{depths[key]:02d}' for key in ids}, 'layers'


def _tree_positions(source: StructuredObject, groups: dict[str, str]) -> dict:
    """Deterministic branch-aligned presentation of a unique-parent forest.

    Iterative postorder avoids recursion limits. Disjoint sibling subtrees
    occupy disjoint leaf intervals; a parent is centered over its children.
    The renderer still owns drawing, viewport, and selection/paging.
    """
    children = {node['id']: [] for node in source.nodes}
    labels = {node['id']: node.get('label') or node['id'] for node in source.nodes}
    ordinals = {}
    parented = set()
    for edge in source.edges:
        children[edge['source_id']].append(edge['target_id'])
        parented.add(edge['target_id'])
        if edge.get('ordinal') is not None:
            ordinals[edge['target_id']] = edge['ordinal']
    def order(node):
        return (node not in ordinals, ordinals.get(node, 0), labels[node], node)
    roots = sorted(set(children) - parented, key=order)
    positions = {}
    next_leaf = 0
    for root in roots:
        stack = [(root, False)]
        while stack:
            node, visited = stack.pop()
            kids = children[node]
            if not visited and kids:
                stack.append((node, True))
                stack.extend((child, False) for child in sorted(kids, key=order, reverse=True))
                continue
            if kids:
                xs = [positions[child]['x'] for child in kids]
                x = (min(xs) + max(xs)) / 2
            else:
                x = 145 + next_leaf * 205
                next_leaf += 1
            depth = int(groups[node].split('-', 1)[1])
            positions[node] = {'x': x, 'y': 95 + depth * 185}
        next_leaf += 1  # visual gap between independent roots
    return positions


def hierarchy_context(source: StructuredObject, view: dict, metadata: dict) -> dict:
    """Detached structural facts, exact bindings and explicit population anchors.

    No membership inferred from path prefixes, ancestry or matching labels.
    Multi-node/merged bindings are visible as declared context, never promoted
    to eligible single-node estimators. Unknown mappings remain unknown.
    """
    hierarchical = source.topology['kind'] in {'tree', 'forest', 'dag'}
    nodes = {node['id']: {'level': int(node['group'][6:]) if hierarchical else None,
                         'incoming': [], 'outgoing': [], 'anchors': [], 'bindings': [],
                         'eligible_variables': []} for node in view['nodes']}
    for edge in view['edges']:
        nodes[edge['source']]['outgoing'].append(edge['target'])
        nodes[edge['target']]['incoming'].append(edge['source'])
    populations = metadata.get('populations', [])
    selected = metadata.get('population_id')
    for population in populations:
        anchor = population.get('anchor')
        if anchor is not None:
            nodes[anchor]['anchors'].append(population['id'])
        for binding in population.get('bindings', []):
            for node_id in binding['node_ids']:
                nodes[node_id]['bindings'].append({
                    'population_id': population['id'], 'variable_id': binding['variable_id'],
                    'direct': len(binding['node_ids']) == 1 and not binding['merged_sources']})
    mappings = metadata.get('verified_mappings')
    if mappings is not None:
        for binding in mappings:
            node = nodes[binding['node_id']]
            node['eligible_variables'].append(binding['variable_id'])
            if not populations:
                node['bindings'].append({'population_id': None, 'variable_id': binding['variable_id'], 'direct': True})
    for node in nodes.values():
        node['role'] = ('active_observed' if node['eligible_variables'] else
                        'other_binding' if node['bindings'] else
                        'unmapped' if mappings is None else 'structural_only')
    return {'schema': 'ml-lab.hierarchy-display-context@1', 'selected_population': selected,
            'topology': source.topology['kind'], 'mapping_declared': mappings is not None,
            'mapping_origin': metadata.get('mapping_origin'), 'nodes': nodes,
            'notice': 'Only explicit anchors and declared bindings are marked. Structural adjacency is not statistical dependence.'}


def make_shared_graph_view(source: StructuredObject, *, fingerprint: str) -> dict:
    """Create a detached, full source-structure view, with original identity.

    No hard cap on source node or edge totals: PAH_Shared displays large graphs
    through explicit overview and navigable pages, never silent sampling.
    Source-edge orientation remains source orientation; neither hierarchy edges
    nor association links become statistical/probabilistic relationships.
    """
    if not isinstance(source, StructuredObject):
        raise StructuredContractError('validated StructuredObject required')
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64 or
            any(c not in '0123456789abcdef' for c in fingerprint)):
        raise StructuredContractError('source SHA-256 fingerprint required')
    # Display identifiers and labels preserve their complete, validated source
    # values. The shared renderer abbreviates only the visible SVG label and
    # keeps full text in its accessible tooltip and source record inspector.
    groups, layout = _display_groups(source)
    positions = _tree_positions(source, groups) if source.topology['kind'] in {'tree', 'forest'} else {}
    if positions:
        layout = 'recorded'
    directed = source.topology['kind'] != 'undirected_graph'
    trace = 'rooted_hierarchy' in source.capabilities
    return {
        'schema': GRAPH_SCHEMA,
        'view_id': 'ml-lab-original-structure',
        'source_revision': 'sha256:' + fingerprint,
        'graph_role': 'source_structure',
        'title': ('Header-encoded hierarchy' if source.provenance.get('topology_policy') == 'header_encoded_hierarchy' else 'Original structured object'),
        'nodes': [
            {'id': node['id'], 'label': node.get('label') or node['id'],
             'kind': node['kind'], 'group': groups[node['id']],
             **({'position': positions[node['id']]} if node['id'] in positions else {})}
            for node in source.nodes
        ],
        'edges': [
            {'id': edge['id'], 'source': edge['source_id'], 'target': edge['target_id'],
             'kind': edge['kind'], 'directed': directed, 'traceable': bool(trace and directed),
             'label': edge['kind']}
            for edge in source.edges
        ],
        'display': {
            'layout': layout,
            'coverage': {'scope': 'exhaustive', 'total_nodes': len(source.nodes),
                         'total_edges': len(source.edges)},
        },
        'overlays': {'nodes': {}, 'edges': {}},
    }


def make_shared_graph_payload(source: StructuredObject, *, fingerprint: str, metadata: dict | None = None) -> dict:
    """Owner-controlled inspector data, not extra fields of the shared contract."""
    view = make_shared_graph_view(source, fingerprint=fingerprint)
    # Detached original records retain provenance without altering display nodes.
    original = source.to_dict()
    return {
        'view': view,
        'hierarchy_context': hierarchy_context(source, view, metadata or {}),
        'inspector': {
            'nodes': {node['id']: node for node in original['nodes']},
            'edges': {edge['id']: edge for edge in original['edges']},
        },
        'notice': ('Source topology only. Graph edges are not estimated dependencies; '
                   'no variance, entropy, MI, CMI or pruning score has been computed.'),
    }
