"""WCS-04: resolve the existing active table into its logical source.

No second dataset registry. The structured view is a generation-scoped pointer
in the same project store, not a new dataset or a materialized graph.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from ml_lab.experiments.workbench import WorkbenchConflict
from ml_lab.structured import StructuredContractError
from .internal_artifact_selection import INTERNAL_XML_KIND, read_internal_xml
from .structured_workbench import read_source


def logical_summary(root, context):
    """Describe the selected population without building a graph or estimating."""
    if context['status'] != 'ready':
        return None
    selected = context['active_dataset']
    path = selected['path']
    manifest = Path(root) / (path + '.collection.json')
    result = {'path': path, 'dataset_id': selected['dataset_id'],
              'sha256': selected['sha256'], 'population': 'table_rows',
              'structural_status': 'flat_table', 'manifest_path': None,
              'artifact_id': None, 'child_tables': []}
    if not (manifest.exists() or manifest.is_symlink() or selected.get('collection_manifest')):
        from .header_hierarchy import detect_header_policy
        try:
            if detect_header_policy(selected.get('column_names', ())) in ('absolute_slash', 'paths:/'):
                result['structural_status'] = 'header_encoded_hierarchy'
        except StructuredContractError as exc:
            result.update(structural_status='ambiguous_headers', error=str(exc))
        return result
    result.update(population='main_collection_rows', structural_status='unavailable',
                  manifest_path=path + '.collection.json')
    try:
        from ml_lab.artifacts.discovery import _collection, _root
        item = _collection(_root(root), result['manifest_path'])
        d = item.descriptor
        if d.kind != 'xml_collection' or item.verification.status != 'verified':
            raise StructuredContractError('Collection publication is not verified.')
        main = next(m for m in d.files if m.role == 'main_dataset')
        anchor = next(m for m in d.files if m.path == d.primary_path)
        if (main.path, main.sha256) != (path, selected['sha256']):
            raise StructuredContractError('Collection does not match active table.')
        pin = selected.get('collection_manifest')
        if pin and pin != {'path': d.primary_path, 'sha256': anchor.sha256}:
            raise StructuredContractError('Collection manifest changed; reselect in Data.')
        result.update(artifact_id=d.artifact_id, structural_status='verified_collection',
                      manifest_pinned=bool(pin),
                      child_tables=[m.path for m in d.files if m.role == 'child_dataset'])
    except (ValueError, OSError, TypeError, KeyError, StopIteration, RecursionError) as exc:
        result['error'] = str(exc)
    return result


def resolve_active_source(root, context):
    if context['status'] == 'empty':
        return None, None
    if context['status'] != 'ready':
        raise StructuredContractError('Active dataset changed or is unavailable; reselect in Data.')
    summary = logical_summary(root, context)
    if summary['structural_status'] == 'verified_collection':
        # Never use the generic CSV adapter for a known XML publication.
        source, metadata = read_internal_xml(root, summary['manifest_path'],
                                             artifact_id=summary['artifact_id'])
        pinned = context['active_dataset'].get('collection_manifest')
        if pinned and metadata.get('source_file_sha256') != pinned['sha256']:
            raise StructuredContractError('Active collection manifest changed; reselect in Data.')
    elif summary['structural_status'] in ('flat_table', 'header_encoded_hierarchy', 'ambiguous_headers'):
        source, metadata = read_source(root, summary['path'], 'auto')
        pinned = context['active_dataset'].get('matrix_manifest')
        lineage = context['active_dataset'].get('provenance')
        if (metadata.get('source_file_sha256') != summary['sha256'] or
                (pinned and (metadata.get('matrix_manifest_sha256') != pinned['sha256'] or
                             metadata.get('matrix_provenance_sha256') != (lineage or {}).get('sha256')))):
            raise StructuredContractError('Active table or collection changed; reselect in Data.')
    else:
        raise StructuredContractError('Active collection hierarchy unavailable: ' +
                                      summary.get('error', 'publication verification failed'))
    return source, metadata


class StructuredViewConflict(StructuredContractError):
    """A browser operation no longer belongs to the selected source."""


_UNCHECKED = object()


def _view_from_row(row, context):
    if row is None or row['generation'] != context['generation']:
        return None
    return {'mode': row['mode'], 'selection': json.loads(row['selection_json'])}


def load_view(store, context):
    with store._connection() as db:
        row = db.execute('SELECT generation, mode, selection_json FROM workbench_structured_view WHERE instance_id = ?',
                         (context['instance_id'],)).fetchone()
    return _view_from_row(row, context)


def view_binding(context, view):
    """Bind exact path, interpretation, revision, mode and instance generation.

    Source hashes alone can be identical for distinct project files. This is a
    stale-view guard, not an authorization token or a replacement for read_source.
    """
    if not view or not view['selection'] or (view['mode'] == 'active' and context['status'] != 'ready'):
        return None
    payload = ['structured-view@1', context['instance_id'], context['generation'], view]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def require_view_binding(context, view, *, binding=None, revision=None, generation=None):
    """Validate supplied pins. Older programmatic clients may omit the new pin."""
    current = view_binding(context, view)
    if current is None:
        raise StructuredViewConflict('Dataset selection changed or cleared; reopen Structural Uncertainty.')
    if ((binding is not None and binding != current) or
            (revision is not None and revision != view['selection']['sha256']) or
            (generation is not None and str(generation) != str(context['generation']))):
        raise StructuredViewConflict('Source selection changed; reopen Structural Uncertainty.')
    return current


def save_view(store, context, mode, selection, *, expected_view=_UNCHECKED):
    if mode not in ('active', 'manual', 'cleared'):
        raise ValueError('Invalid structured view mode')
    with store._connection(write=True) as db:
        row = db.execute('SELECT generation FROM workbench_instances WHERE instance_id = ?',
                         (context['instance_id'],)).fetchone()
        if row is None or row['generation'] != context['generation']:
            raise WorkbenchConflict('Active dataset changed; reopen Structural Uncertainty.')
        if expected_view is not _UNCHECKED:
            previous = db.execute('SELECT generation, mode, selection_json FROM workbench_structured_view WHERE instance_id = ?',
                                  (context['instance_id'],)).fetchone()
            if _view_from_row(previous, context) != expected_view:
                raise StructuredViewConflict('Source selection changed during opening; reopen Structural Uncertainty.')
        db.execute('''INSERT INTO workbench_structured_view(instance_id, generation, mode, selection_json)
                      VALUES (?, ?, ?, ?) ON CONFLICT(instance_id) DO UPDATE SET
                      generation=excluded.generation, mode=excluded.mode, selection_json=excluded.selection_json''',
                   (context['instance_id'], context['generation'], mode, json.dumps(selection)))


def verified_view_selection(store, context):
    view = load_view(store, context)
    require_view_binding(context, view)
    return view['selection']
