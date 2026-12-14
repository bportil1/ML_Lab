"""Project-owned publication of a finalized universal matrix.

The owner replays a revision-bound request, never accepts client-produced CSV or
manifest bytes, and publishes a complete directory before dataset activation.
The existing ExperimentStore selection and Data Lab lineage remain authoritative.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .matrix_exchange import decode_working_matrix_export

RECIPE_SCHEMA = 'ml-lab.matrix-finalization-recipe@1'
EXPORT_SCHEMA = 'pah-shared.matrix-delimited-export@1'


def matrix_manifest_path(path):
    path = Path(path)
    return path.with_suffix(path.suffix + '.matrix.json')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Matrix data and manifest must be regular local files')
    return path.read_bytes()


def _provenance_bytes(path):
    sidecar = Path(str(path) + '.provenance.json')
    if not sidecar.exists() and not sidecar.is_symlink():
        return None
    return _bytes(sidecar)


def _manifest_hash_from_event(raw):
    if raw is None:
        return None
    event = json.loads(raw)
    if not isinstance(event, dict):
        return None
    recipe = event.get('recipe')
    if isinstance(recipe, dict) and recipe.get('schema') == RECIPE_SCHEMA:
        snapshot = recipe.get('snapshot')
        if not isinstance(snapshot, dict):
            raise ValueError('Invalid recorded matrix finalization recipe')
        digest = snapshot.get('matrix_manifest_sha256')
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError('Missing recorded matrix manifest checksum')
        return digest
    return None


def _recorded_manifest_hash(path):
    try:
        raw = _provenance_bytes(path)
        if raw is not None:
            json.loads(raw)
    except (OSError, ValueError, TypeError):
        if matrix_manifest_path(path).exists():
            raise
        return None  # Ordinary lineage is independently validated by its owner.
    # A recognizable but damaged matrix recipe must not fall back to plain CSV.
    return _manifest_hash_from_event(raw)


def has_matrix_manifest(path):
    sidecar = matrix_manifest_path(path)
    return sidecar.exists() or sidecar.is_symlink() or _recorded_manifest_hash(path) is not None


def read_registered_matrix_binding(path):
    """Verify the table, manifest and optional lineage as one captured binding."""
    path = Path(path)
    sidecar = matrix_manifest_path(path)
    collection = path.with_suffix(path.suffix + '.collection.json')
    if collection.exists() or collection.is_symlink():
        raise ValueError('Conflicting matrix and collection manifests')
    raw, metadata = _bytes(path), _bytes(sidecar)
    digest = _sha(metadata)
    lineage = _provenance_bytes(path)
    recorded = _manifest_hash_from_event(lineage)
    if recorded is not None and recorded != digest:
        raise ValueError('Registered matrix manifest checksum mismatch')
    manifest = json.loads(metadata)
    if not isinstance(manifest, dict) or manifest.get('format') != path.suffix.lower()[1:]:
        raise ValueError('Matrix manifest does not match the dataset format')
    decoded = decode_working_matrix_export({'schema': EXPORT_SCHEMA, 'text': raw.decode('utf-8'), 'manifest': manifest})
    if 'xml_population_origin' in manifest:
        from .xml_population_matrix import validate_population_origin
        validate_population_origin(manifest['xml_population_origin'], [r['id'] for r in decoded['rows']])
    metadata_ids = manifest.get('predictor_metadata_ids', [])
    if (not isinstance(metadata_ids, list) or any(not isinstance(v, str) for v in metadata_ids)
            or len(set(metadata_ids)) != len(metadata_ids)
            or not set(metadata_ids) <= {c['id'] for c in decoded['columns']}):
        raise ValueError('Invalid matrix metadata column identities')
    if (_bytes(path) != raw or _bytes(sidecar) != metadata
            or _provenance_bytes(path) != lineage
            or collection.exists() or collection.is_symlink()):
        raise ValueError('Registered matrix changed during resolution')
    return decoded, manifest, digest, None if lineage is None else _sha(lineage)


def read_registered_matrix(path):
    """Verify the explicit format and reconstruct all scalar values and IDs."""
    decoded, manifest, digest, _ = read_registered_matrix_binding(path)
    return decoded, manifest, digest


def registered_matrix_frame(path):
    import pandas as pd
    decoded, manifest, digest = read_registered_matrix(path)
    # Preserve text including NA, leading zeros and empty strings. Dataframes
    # collapse absent and explicit null to missing; the matrix manifest does not.
    frame = pd.DataFrame({c['title']: pd.Series(
        [r['values'].get(c['id']) for r in decoded['rows']], dtype=object)
        for c in decoded['columns']})
    frame.attrs['matrix_columns'] = {c['title']: {**c, 'predictor_metadata':
        c['id'] in manifest.get('predictor_metadata_ids', [])} for c in decoded['columns']}
    frame.attrs['matrix_missingness'] = {
        c['title']: {
            'absent': sum(c['id'] not in r['values'] for r in decoded['rows']),
            'explicit_null': sum(c['id'] in r['values'] and r['values'][c['id']] is None for r in decoded['rows']),
            'empty': sum(r['values'].get(c['id']) == '' for r in decoded['rows']),
        } for c in decoded['columns']}
    frame.attrs['matrix_manifest_sha256'] = digest
    frame.attrs['matrix_file_sha256'] = manifest['sha256']
    return frame


def _output_directory(project_root, output_root):
    project = Path(project_root).expanduser().resolve(strict=True)
    if not project.is_dir():
        raise ValueError('Matrix publication requires a project directory')
    output = Path(output_root).expanduser()
    if not output.is_absolute():
        output = project / output
    if '..' in output.parts or not output.is_relative_to(project):
        raise ValueError('Matrix output must be inside the active project')
    current = project
    for part in output.relative_to(project).parts:
        current /= part
        if current.is_symlink():
            raise ValueError('Matrix output directory must not contain symlinks')
        current.mkdir(exist_ok=True)
    if output.resolve() != output:
        raise ValueError('Matrix output path was redirected')
    return output


def register_owned_matrix(path, request, *, project_root, output_root='analysis/data/derived', header_mode='auto', collection_manifest=None):
    """Publish a new table, exchange manifest and ordinary Data Lab provenance.

    A unique hidden staging directory prevents discovery of incomplete results.
    An exception removes only that operation's staging files. No source or
    previously published output is overwritten. Activation belongs to the caller.
    """
    from .matrix_owner import finalize_owned_matrix, resolve_matrix_source, MatrixSourceError
    from .provenance import persist_transformation_provenance

    source = Path(path).expanduser().absolute()
    result = finalize_owned_matrix(source, request, header_mode=header_mode, collection_manifest=collection_manifest)
    source_frame = None
    if (collection_manifest is not None or (header_mode != "auto" and not request["source"].get("matrix_manifest_sha256")
            and not request["source"].get("collection_manifest_sha256"))):
        # Record the actual explicitly interpreted source, not a second auto-header guess.
        import pandas as pd
        snapshot = resolve_matrix_source(source, expected_source=request["source"], header_mode=header_mode, collection_manifest=collection_manifest)
        columns = snapshot["columns"]
        source_frame = pd.DataFrame(
            [[row["values"].get(c["id"]) for c in columns] for row in snapshot["rows"]],
            columns=[c["title"] for c in columns], dtype=object)
    decoded = decode_working_matrix_export(result)
    if not decoded['rows']:
        raise MatrixSourceError('A registered dataset requires at least one observation')
    output = _output_directory(project_root, output_root)
    destination = output / ('matrix-' + uuid.uuid4().hex)
    staging = Path(tempfile.mkdtemp(prefix='.matrix-staging-', dir=output))
    filename = 'matrix.' + result['manifest']['format']
    temporary, published = staging / filename, destination / filename
    try:
        temporary.write_bytes(result['text'].encode('utf-8'))
        manifest_bytes = (json.dumps(result['manifest'], ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
        matrix_manifest_path(temporary).write_bytes(manifest_bytes)
        recipe = {'schema': RECIPE_SCHEMA, 'source': request['source'],
                  'working_source': request['working_source'], 'operations': request['operations'],
                  'column_ids': request['column_ids'], 'format': request['format'],
                  'matrix_manifest_sha256': _sha(manifest_bytes), 'header_mode': header_mode}
        event = persist_transformation_provenance(
            source_path=source, derived_path=temporary, published_path=published,
            manifest_path=matrix_manifest_path(published), recipe=recipe, source_frame=source_frame,
            operations=[{'type': 'finalize_matrix', 'working_operations': len(request['operations'])}])
        if event['source']['sha256'] != request['source']['file_sha256']:
            raise MatrixSourceError('Source changed while publishing matrix')
        if event['derived']['rows'] != len(decoded['rows']) or event['derived']['column_names'] != [c['title'] for c in decoded['columns']]:
            raise MatrixSourceError('Published dataset identity differs from finalized matrix')
        # Recheck source and all companion bindings after lineage preparation.
        resolve_matrix_source(source, expected_source=request['source'], header_mode=header_mode, collection_manifest=collection_manifest)
        read_registered_matrix(temporary)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError('Matrix publication destination already exists')
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {'schema': 'ml-lab.matrix-registration@1', 'path': str(published),
            'rows': event['derived']['rows'], 'columns': event['derived']['column_names'],
            'derived_sha256': event['derived']['sha256'], 'provenance_event_id': event['event_id'],
            'manifest_path': str(matrix_manifest_path(published))}
