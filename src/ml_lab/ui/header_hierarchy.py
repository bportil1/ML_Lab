"""Header-declared topology, not recovered XML occurrence topology.

Slash paths are detected automatically; other separators are opt-in.
Exact source headers are observation identifiers even when labels are shortened.
"""
from __future__ import annotations

import hashlib
import json
from ml_lab.structured import StructuredContractError


def split_header(name: str, separator: str) -> tuple[str, ...]:
    if not separator or '\\' in separator or any(c in separator for c in '{}\r\n\x00'):
        raise StructuredContractError('Choose a nonempty path separator without backslashes, braces or newlines.')
    # Leading slash denotes an absolute path. Other separators are literal.
    text = name[1:] if separator == '/' and name.startswith('/') else name
    parts, current, i, namespace = [], [], 0, False
    while i < len(text):
        c = text[i]
        if c == '\\' and (text.startswith(separator, i + 1) or text.startswith('\\', i + 1)):
            token = separator if text.startswith(separator, i + 1) else '\\'
            current.append(token)
            i += 1 + len(token)
            continue
        # Clark-notation namespaces may contain URI slashes/dots. Preserve them.
        if c == '{' and (not current or current == ['@']):
            namespace = True
        elif c == '}' and namespace:
            namespace = False
        if not namespace and text.startswith(separator, i):
            parts.append(''.join(current)); current = []; i += len(separator)
        else:
            current.append(c); i += 1
    parts.append(''.join(current))
    if namespace or any(not part.strip() for part in parts):
        raise StructuredContractError(f'Ambiguous or empty path segment in header {name!r}; choose a different separator or Flat table.')
    return tuple(parts)


def detect_header_policy(headers):
    """Recognize slash-delimited headers, including relative paths."""
    headers = tuple(headers)
    absolute = [name for name in headers if name.startswith('/')]
    # Parse all absolute headers, not only the first multilevel one.
    parsed = [split_header(name, '/') for name in absolute]
    if any(len(parts) > 1 for parts in parsed):
        return 'absolute_slash'
    if not absolute and any('/' in name for name in headers):
        if any(len(split_header(name, '/')) > 1 for name in headers):
            return 'paths:/'
    return 'flat'


def header_topology(headers, *, table_name, policy):
    """Return nodes, edges, bindings, resolved policy, and explanatory warnings.

    Mixed literal headers are isolated under the table root. A prefix may itself
    be an observed node. Two headers decoding to the same path are rejected.
    """
    auto = policy == 'auto'
    absolute = [name for name in headers if name.startswith('/')]
    if auto:
        # Only absolute slash paths with a nontrivial hierarchy are strong evidence.
        policy = detect_header_policy(headers)
    separator = '/' if policy == 'absolute_slash' else policy.removeprefix('paths:') if policy.startswith('paths:') else None
    if policy != 'flat' and separator is None:
        raise StructuredContractError('Unknown header interpretation.')
    nodes = [{'id': 'table', 'kind': 'table', 'label': table_name,
              'attributes': {'source_type': 'delimited_table'}}]
    edges, bindings, warnings = [], [], []
    prefixes = {}
    bound = set()
    for index, name in enumerate(headers):
        # Auto does not infer structure from relative or punctuation-heavy names.
        if policy == 'flat' or (policy == 'absolute_slash' and not name.startswith('/')):
            node_id = f'column:{index}'
            nodes.append({'id': node_id, 'kind': 'column', 'label': name,
                          'attributes': {'column': name, 'column_index': index}})
            edges.append({'id': f'edge:{index}', 'kind': 'has_column', 'source_id': 'table', 'target_id': node_id, 'ordinal': index})
        else:
            parts = split_header(name, separator)
            parent = 'table'
            for depth in range(1, len(parts) + 1):
                prefix = parts[:depth]
                if prefix not in prefixes:
                    token = json.dumps(prefix, ensure_ascii=False, separators=(',', ':'))
                    node_id = 'header-path:' + hashlib.sha256(token.encode()).hexdigest()
                    node = {'id': node_id, 'kind': 'header_path', 'label': prefix[-1],
                            'attributes': {'path_segments': list(prefix), 'header_derived': True}}
                    prefixes[prefix] = node
                    nodes.append(node)
                    edges.append({'id': f'edge:{node_id}', 'kind': 'header_path_parent',
                                  'source_id': parent, 'target_id': node_id})
                node = prefixes[prefix]
                parent = node['id']
            node_id = parent
            if node_id in bound:
                raise StructuredContractError(f'Multiple columns decode to the same path at {name!r}; choose Flat table or correct the headers.')
            node['kind'] = 'column'
            node['attributes'].update(column=name, column_index=index)
        bound.add(node_id)
        bindings.append({'node_id': node_id, 'variable_id': name})
    if policy != 'flat':
        warnings.append('Hierarchy is encoded by column headers, not recovered original XML topology. Prefix nodes do not imply observed values, presence, occurrence counts or statistical independence.')
        if policy == 'absolute_slash' and len(absolute) != len(headers):
            warnings.append('Non-absolute headers remain individual columns at the table root.')
    elif auto and any('.' in name or '::' in name or '/' in name for name in headers):
        warnings.append('Potential path separators detected; names remain literal until a path separator is explicitly selected.')
    return nodes, edges, bindings, policy, warnings
