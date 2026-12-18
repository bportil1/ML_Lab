"""HDM-05: non-destructive, owner-authorized preview of selected JSON subtrees.

This is a complete-cell structural preview, not an extractor. Every request is
rebound to an exact owner-resolved source revision, row and column. No data is
written, registered, sent out of process or interpreted as scientific samples.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from .hierarchical_intake import _source_id, _strict_json, _token, inspect_owned_structured_cell
from .hierarchical_view import _path, _walk, _kind
from .matrix_owner import MatrixSourceError


def _natural(value: Any, field: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise MatrixSourceError(f'{field} must be a {"positive" if positive else "nonnegative"} integer')
    return value


def _children(value: Any):
    if isinstance(value, dict):
        return [(('key', key), item) for key, item in value.items()]
    if isinstance(value, list):
        return [(('index', index), item) for index, item in enumerate(value)]
    return []


def _segment(pair: tuple[str, str | int]) -> dict:
    return {pair[0]: pair[1]}


def _coverage(value: Any, root_paths: list[tuple], *, source: dict, row_id: str,
              column_id: str, column_title: str, offset: int, limit: int) -> dict:
    """Iterative full-cell accounting; page only node identities, never data.

    ``record_nodes`` counts object-valued direct array children, not inferred
    observations. ``absent_peer_fields`` counts missing keys relative to the
    union of keys in each *homogeneous* array of objects. This is not JSON null.
    """
    lookup = {path: index for index, path in enumerate(root_paths)}
    root_totals = [{'node_count': 0, 'record_nodes': 0, 'null_nodes': 0,
                    'absent_peer_fields': 0} for _ in root_paths]
    counts = {'source_nodes':0,'included_nodes':0,'source_record_nodes':0,'included_record_nodes':0,
              'source_null_nodes':0,'included_null_nodes':0,
              'source_absent_peer_fields':0,'included_absent_peer_fields':0}
    included,excluded=[],[]
    stack = [((), value, None, None, 0)]  # path, value, parent kind, selection, peer-key absences
    while stack:
        path, node, parent_type, selected, missing_peers = stack.pop()
        selected = lookup.get(path,selected)
        inside = selected is not None
        is_record = parent_type == 'array' and isinstance(node, dict)
        is_null = node is None
        counts['source_nodes']+=1
        counts['source_record_nodes']+=int(is_record)
        counts['source_null_nodes']+=int(is_null)
        counts['source_absent_peer_fields']+=missing_peers
        if inside:
            counts['included_nodes']+=1
            counts['included_record_nodes']+=int(is_record)
            counts['included_null_nodes']+=int(is_null)
            stats=root_totals[selected]
            stats['node_count']+=1
            stats['record_nodes']+=int(is_record)
            stats['null_nodes']+=int(is_null)
            counts['included_absent_peer_fields']+=missing_peers
            stats['absent_peer_fields']+=missing_peers
        target=included if inside else excluded
        ordinal=counts['included_nodes']-1 if inside else counts['source_nodes']-counts['included_nodes']-1
        if offset<=ordinal<offset+limit:
            label = column_title if not path else path[-1][1] if path[-1][0]=='key' else f'[{path[-1][1]}]'
            if not isinstance(label,str):label=str(label)
            target.append({'node_id':_token(source,row_id,column_id,
                                            segment=['node-path', [_segment(x) for x in path]]),
                           'segments':[_segment(x) for x in path],
                           'label':label,'kind':_kind(node),'record_node':is_record})
        # Calculate sparse peer fields on each actual record rather than the
        # enclosing array. Selecting only an individual record must preserve
        # its missing-key count relative to the observed sibling field union.
        peers=None
        if isinstance(node,list) and node and all(isinstance(item,dict) for item in node):
            peers=set().union(*(set(item) for item in node))
        if isinstance(node, (list,dict)):
            children=_children(node)
            for segment,child in reversed(children):
                if segment[0]=='key' and '\x00' in segment[1]:
                    raise MatrixSourceError('JSON object key contains NUL and cannot have an HDM path')
                missing=len(peers)-len(child) if peers is not None else 0
                stack.append((path+(segment,),child,
                              'array' if isinstance(node,list) else 'object',selected,missing))
    counts['excluded_nodes']=counts['source_nodes']-counts['included_nodes']
    counts['excluded_record_nodes']=counts['source_record_nodes']-counts['included_record_nodes']
    counts['excluded_null_nodes']=counts['source_null_nodes']-counts['included_null_nodes']
    counts['excluded_absent_peer_fields']=counts['source_absent_peer_fields']-counts['included_absent_peer_fields']
    def page(rows,total):
        return {'offset':offset,'items':rows,'next_offset':offset+len(rows) if offset+len(rows)<total else None}
    return {'totals':counts,'roots':root_totals,
            'samples':{'included':page(included,counts['included_nodes']),
                       'excluded':page(excluded,counts['excluded_nodes']),
                       'limit':limit}}


def preview_owned_structured_selection(
    path: str | Path, payload: dict, *, header_mode: str = 'auto',
    collection_manifest: str | Path | None = None,
) -> dict:
    """Return source-pinned totals and paged identity previews, without extraction."""
    if not isinstance(payload,dict) or payload.get('mode')!='selection_preview':
        raise MatrixSourceError('Expected a selection_preview request object')
    source=payload.get('source')
    if not isinstance(source,dict):
        raise MatrixSourceError('Pinned source identity is required')
    row_id,column_id=payload.get('row_id'),payload.get('column_id')
    if not isinstance(row_id,str) or not isinstance(column_id,str):
        raise MatrixSourceError('Exact row and column identities are required')
    inspection=inspect_owned_structured_cell(
        path,row_id=row_id,column_id=column_id,expected_source=source,
        header_mode=header_mode,collection_manifest=collection_manifest,include_children=False)
    if inspection['status']!='parsed':
        raise MatrixSourceError('A valid structured source cell is required for selection preview')
    hdm=inspection['hierarchical_matrix']
    try:
        from pah_shared import (
            HIERARCHICAL_SELECTION_PREVIEW_SCHEMA,validate_hierarchical_selection,
            canonical_selection_paths,
        )
    except ImportError as exc:
        raise MatrixSourceError('Selection requires PAH_Shared HDM-05 contracts') from exc
    pinned_source=_source_id(inspection['source'])
    recipe=validate_hierarchical_selection(
        payload.get('selection'),expected_source=pinned_source,
        expected_matrix_id=hdm['matrix_id'],
        expected_cell={'row_id':row_id,'column_id':column_id})
    root_paths=list(canonical_selection_paths(recipe))
    parsed=_strict_json(inspection['original_text'])
    # A client ID is just a claim. Derive it from the actual path/source; never
    # trust it to resolve arbitrary data or to authorize access.
    roots=[]
    for bound,path_segments in zip(recipe['roots'],root_paths):
        path_parts=[_segment(part) for part in path_segments]
        actual=_token(pinned_source,row_id,column_id,segment=['node-path',path_parts])
        if actual!=bound['node_id']:
            raise MatrixSourceError('Selected node identity does not match the pinned structural path')
        value=_walk(parsed,path_parts)
        label=inspection['column_title'] if not path_segments else (
            path_segments[-1][1] if path_segments[-1][0]=='key' else f'[{path_segments[-1][1]}]')
        roots.append({'node_id':actual,'segments':path_parts,'label':label,
                      'kind':_kind(value),'direct_children':len(value) if isinstance(value,(dict,list)) else 0})
    offset=_natural(payload.get('sample_offset',0),'sample_offset')
    limit=_natural(payload.get('sample_limit',20),'sample_limit',positive=True)
    coverage=_coverage(parsed,root_paths,source=pinned_source,row_id=row_id,column_id=column_id,
                       column_title=inspection['column_title'],offset=offset,limit=limit)
    for summary,stats in zip(roots,coverage['roots']):
        summary.update(stats)
    fingerprint=sha256(json.dumps(recipe,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
    return {'schema':HIERARCHICAL_SELECTION_PREVIEW_SCHEMA,'scope':'whole_cell_read_only',
            'source':pinned_source,'matrix_id':hdm['matrix_id'],
            'cell':{'row_id':row_id,'column_id':column_id},'selection':recipe,
            'selection_fingerprint':'sha256:'+fingerprint,
            'totals':coverage['totals'],'roots':roots,'samples':coverage['samples']}
