"""HDM-09: owner-managed, local, immutable hierarchical artifact publication.

Portable bundles (PAH_Shared) preserve exact typed nested cells and source
provenance. ML_Lab validates owner authority, stages a private directory,
checks its manifest and payload, and atomically publishes it inside the
selected project. No implicit activation of scalar table-v1 occurs.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from uuid import uuid4

from .matrix_owner import MatrixSourceChanged, MatrixSourceError

PUBLICATION_SCHEMA = 'ml-lab.hierarchical-publication@1'
BUNDLE_NAME = 'bundle.hdm.json'
MANIFEST_NAME = 'manifest.json'
OUTPUT_DEFAULT = 'analysis/data/derived'


def _sha(raw: bytes) -> str:
    return 'sha256:' + sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode('utf-8')


def _output_dir(project_root: str | Path, output_root: str | Path, *, create: bool) -> Path:
    project = Path(project_root).expanduser().resolve(strict=True)
    if not project.is_dir():
        raise MatrixSourceError('Publication project root must be a directory')
    raw = Path(output_root).expanduser()
    if '..' in raw.parts:
        raise MatrixSourceError('Publication output may not traverse parent directories')
    candidate = raw if raw.is_absolute() else project / raw
    if not candidate.is_relative_to(project):
        raise MatrixSourceError('Hierarchical publication must stay within the active project')
    current = project
    for part in candidate.relative_to(project).parts:
        current /= part
        if current.is_symlink():
            raise MatrixSourceError('Hierarchical publication paths may not contain symlinks')
        if create:
            current.mkdir(exist_ok=True)
        if current.exists() and not current.is_dir():
            raise MatrixSourceError('Hierarchical publication output is not a directory')
    return candidate


def _artifact_paths(path: str | Path, *, project_root: str | Path,
                    output_root: str | Path) -> tuple[Path, Path, Path]:
    output = _output_dir(project_root, output_root, create=False)
    candidate = Path(path).expanduser().absolute()
    bundle = candidate / BUNDLE_NAME if candidate.name.startswith('hdm-') else candidate
    folder = bundle.parent
    if bundle.name != BUNDLE_NAME or not folder.name.startswith('hdm-') or folder.parent != output:
        raise MatrixSourceError('Select a published hierarchical bundle inside the active project')
    if folder.is_symlink() or bundle.is_symlink():
        raise MatrixSourceError('Published hierarchical bundle must not be symlinked')
    manifest = folder / MANIFEST_NAME
    if manifest.is_symlink():
        raise MatrixSourceError('Publication manifest must not be symlinked')
    return folder, bundle, manifest


def _file_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise MatrixSourceError('Expected a regular local hierarchical publication file')
    return path.read_bytes()


def _read_package(folder: Path) -> dict:
    from pah_shared import validate_hierarchical_portable, make_hierarchical_flat_companion
    bundle_path, manifest_path = folder / BUNDLE_NAME, folder / MANIFEST_NAME
    bundle_raw, manifest_raw = _file_bytes(bundle_path), _file_bytes(manifest_path)
    manifest = json.loads(manifest_raw)
    if not isinstance(manifest, dict) or set(manifest) != {
        'schema', 'bundle_filename', 'bundle_file_sha256', 'bundle_content_sha256',
        'companion_filename', 'companion_file_sha256', 'companion_nested', 'artifact_kind'
    } or manifest['schema'] != PUBLICATION_SCHEMA or manifest['bundle_filename'] != BUNDLE_NAME:
        raise MatrixSourceError('Malformed hierarchical publication manifest')
    if _sha(bundle_raw) != manifest['bundle_file_sha256']:
        raise MatrixSourceChanged('Hierarchical bundle changed since publication')
    portable = validate_hierarchical_portable(json.loads(bundle_raw))
    if portable['content_sha256'] != manifest['bundle_content_sha256'] or portable['kind'] != manifest['artifact_kind']:
        raise MatrixSourceChanged('Published hierarchy identity changed')
    companion_name = manifest['companion_filename']
    if companion_name is not None:
        if companion_name not in ('matrix.csv', 'matrix.tsv') or manifest['companion_nested'] not in ('reject', 'json'):
            raise MatrixSourceError('Unrecognized hierarchical companion declaration')
        companion_path = folder / companion_name
        companion_bytes = _file_bytes(companion_path)
        if _sha(companion_bytes) != manifest['companion_file_sha256']:
            raise MatrixSourceChanged('Hierarchical CSV/TSV companion changed')
        expected = make_hierarchical_flat_companion(
            portable, format=companion_name[-3:], nested=manifest['companion_nested'])
        if companion_bytes != expected['text'].encode('utf-8'):
            raise MatrixSourceChanged('Hierarchical companion differs from typed cells')
    elif manifest['companion_file_sha256'] is not None or manifest['companion_nested'] is not None:
        raise MatrixSourceError('Incomplete hierarchical companion binding')
    # Explicit second read detects ordinary concurrent changes during validation.
    if (_file_bytes(bundle_path) != bundle_raw or _file_bytes(manifest_path) != manifest_raw):
        raise MatrixSourceChanged('Published hierarchy changed while being read')
    return {'bundle': portable, 'manifest': manifest, 'path': str(bundle_path)}


def publish_hierarchical_portable(
    bundle: dict, *, project_root: str | Path, output_root: str | Path = OUTPUT_DEFAULT,
    companion_format: str | None = None, nested: str = 'reject',
) -> dict:
    """Publish validated local content, never overwriting previous artifacts.

    This accepts already detached content. The caller is responsible for
    authorizing its origin; imported content is *not* proof of source authorship.
    """
    from pah_shared import validate_hierarchical_portable, make_hierarchical_flat_companion
    verified = validate_hierarchical_portable(bundle)
    companion = (make_hierarchical_flat_companion(verified, format=companion_format, nested=nested)
                 if companion_format is not None else None)
    output = _output_dir(project_root, output_root, create=True)
    target = output / ('hdm-' + uuid4().hex)
    stage = Path(tempfile.mkdtemp(prefix='.hdm-staging-', dir=output))
    try:
        raw = _json_bytes(verified)
        (stage / BUNDLE_NAME).write_bytes(raw)
        filename = 'matrix.' + companion_format if companion else None
        if companion:
            (stage / filename).write_bytes(companion['text'].encode('utf-8'))
        manifest = {'schema': PUBLICATION_SCHEMA, 'bundle_filename': BUNDLE_NAME,
                    'bundle_file_sha256': _sha(raw),
                    'bundle_content_sha256': verified['content_sha256'],
                    'companion_filename': filename,
                    'companion_file_sha256': companion['sha256'] if companion else None,
                    'companion_nested': nested if companion else None,
                    'artifact_kind': verified['kind']}
        (stage / MANIFEST_NAME).write_bytes(_json_bytes(manifest))
        _read_package(stage)
        if target.exists() or target.is_symlink():
            raise FileExistsError('A derived hierarchical publication already exists')
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    saved = read_published_hierarchical_artifact(target / BUNDLE_NAME,
                      project_root=project_root, output_root=output_root)
    return {'schema': 'ml-lab.hierarchical-publication-receipt@1',
            'path': saved['path'], 'kind': verified['kind'],
            'matrix_id': verified['matrix']['matrix_id'] if verified['matrix'] else None,
            'rows': verified['matrix']['row_count'] if verified['matrix'] else None,
            'columns': [c['key'] for c in verified['matrix']['columns']] if verified['matrix'] else None,
            'content_sha256': verified['content_sha256'], 'companion_path':
            str(target / filename) if filename else None,
            'published': True, 'registered': False, 'scalar_table_v1': False}


def read_published_hierarchical_artifact(
    path: str | Path, *, project_root: str | Path, output_root: str | Path = OUTPUT_DEFAULT,
) -> dict:
    folder, bundle, manifest = _artifact_paths(path, project_root=project_root, output_root=output_root)
    return _read_package(folder)



def import_local_hierarchical_bundle(
    selected_file: str | Path, *, project_root: str | Path,
    output_root: str | Path = OUTPUT_DEFAULT, companion_format: str | None = None,
    nested: str = 'reject',
) -> dict:
    """Explicitly import a trusted-selected local portable JSON file.

    The source file may be outside the project ONLY when an owner deliberately
    supplies its path. No directory discovery, network, or source reauthorization
    is implied; source provenance in an imported bundle is informational.
    """
    from pah_shared import validate_hierarchical_portable
    source = Path(selected_file).expanduser().absolute()
    if source.name != BUNDLE_NAME or source.is_symlink():
        raise MatrixSourceError('Select a regular bundle.hdm.json file for explicit import')
    raw = _file_bytes(source)
    bundle = validate_hierarchical_portable(json.loads(raw))
    if _file_bytes(source) != raw:
        raise MatrixSourceChanged('Imported portable bundle changed during validation')
    return publish_hierarchical_portable(bundle, project_root=project_root,
          output_root=output_root, companion_format=companion_format, nested=nested)


def list_published_hierarchical_artifacts(
    *, project_root: str | Path, output_root: str | Path = OUTPUT_DEFAULT,
) -> dict:
    """Explicit project-local inventory; unverified entries are reported, not hidden."""
    output = _output_dir(project_root, output_root, create=False)
    if not output.exists():
        return {'schema': 'ml-lab.hierarchical-publication-inventory@1', 'items': []}
    items = []
    for folder in sorted(output.iterdir(), key=lambda p: p.name):
        if not folder.name.startswith('hdm-'):
            continue
        try:
            data = read_published_hierarchical_artifact(folder / BUNDLE_NAME,
                                    project_root=project_root, output_root=output_root)
            bundle = data['bundle']
            items.append({'status': 'verified', 'path': data['path'],
                          'kind': bundle['kind'], 'content_sha256': bundle['content_sha256'],
                          'rows': bundle['matrix']['row_count'] if bundle['matrix'] else None,
                          'columns': [c['key'] for c in bundle['matrix']['columns']]
                              if bundle['matrix'] else None})
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            items.append({'status': 'invalid', 'path': str(folder / BUNDLE_NAME),
                          'error': str(exc)})
    return {'schema': 'ml-lab.hierarchical-publication-inventory@1', 'items': items}


def publish_owned_hierarchical_selection(
    source_path: str | Path, artifact: dict, *, project_root: str | Path,
    kind: str = 'extraction', root_index: int | None = None, plan: dict | None = None,
    header_mode: str = 'auto', collection_manifest: str | Path | None = None,
    output_root: str | Path = OUTPUT_DEFAULT, companion_format: str | None = None,
    nested: str = 'reject',
) -> dict:
    """Re-extract from the trusted source and require byte-identical selection.

    A forged client checksum cannot authorize publication. Changed source is
    rejected; already published artifacts can still be reopened independently.
    """
    from pah_shared import validate_hierarchical_extraction, make_hierarchical_portable
    from .hierarchical_extraction import extract_owned_structured_selection
    from .hierarchical_intake import _source_id
    from .matrix_owner import resolve_matrix_source
    verified = validate_hierarchical_extraction(artifact)
    authoritative_source = resolve_matrix_source(
        source_path, header_mode=header_mode, collection_manifest=collection_manifest)['source']
    if _source_id(authoritative_source) != verified['source']:
        raise MatrixSourceChanged('Hierarchical source revision changed before publication')
    recipe = verified['selection']
    binding = verified['cell']
    authoritative = extract_owned_structured_selection(
        source_path, {'mode': 'extract', 'source': authoritative_source,
                      'row_id': binding['row_id'], 'column_id': binding['column_id'],
                      'selection': recipe}, header_mode=header_mode,
        collection_manifest=collection_manifest)
    if authoritative != verified:
        raise MatrixSourceChanged('Detached artifact differs from the current authorized source')
    bundle = make_hierarchical_portable(authoritative, kind=kind, root_index=root_index, plan=plan)
    return publish_hierarchical_portable(bundle, project_root=project_root, output_root=output_root,
                                         companion_format=companion_format, nested=nested)


def browse_published_hierarchical_artifact(
    path: str | Path, payload: dict, *, project_root: str | Path,
    output_root: str | Path = OUTPUT_DEFAULT,
) -> dict:
    """Rebind to verified stored content; never consult an obsolete source path."""
    from .hierarchical_child_matrix import child_matrix_operation
    from .hierarchical_projection import hierarchical_projection_operation
    from .hierarchical_extraction import browse_detached_structured_extraction
    published = read_published_hierarchical_artifact(path, project_root=project_root, output_root=output_root)
    bundle = published['bundle']
    if not isinstance(payload, dict):
        raise MatrixSourceError('Published hierarchy request must be an object')
    mode = payload.get('mode')
    artifact = bundle['extraction']
    if mode == 'open_published':
        return {'schema': 'ml-lab.hierarchical-open-published@1', 'bundle': bundle,
                'path': published['path'], 'manifest': published['manifest']}
    if mode == 'detached':
        return browse_detached_structured_extraction(artifact, payload.get('browse'))
    if bundle['kind'] == 'child' and mode in ('child_preview', 'child_materialize', 'child_browse'):
        if payload.get('root_index') != bundle['root_index']:
            raise MatrixSourceError('Published child matrix root binding differs')
        return child_matrix_operation(artifact, {**payload, 'artifact': artifact})
    if bundle['kind'] == 'projection' and mode in ('projection_preview', 'projection_materialize', 'projection_browse'):
        if payload.get('plan') not in (None, bundle['plan']):
            raise MatrixSourceError('Published projection plan binding differs')
        return hierarchical_projection_operation(artifact,
              {**payload, 'artifact': artifact, 'plan': bundle['plan']})
    raise MatrixSourceError('Operation is not supported by this publication kind')


__all__ = ['PUBLICATION_SCHEMA', 'publish_hierarchical_portable',
           'publish_owned_hierarchical_selection', 'import_local_hierarchical_bundle',
           'list_published_hierarchical_artifacts', 'read_published_hierarchical_artifact',
           'browse_published_hierarchical_artifact']
