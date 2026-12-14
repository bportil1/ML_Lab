"""Owner-backed, complete snapshots for the shared matrix workbench.

A file revision is not a browser page. Read all observations, retain raw scalar
text until an explicit typed transformation, and replay requests against the
current owner source. This module neither writes nor registers datasets.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from .intake import _SAMPLE_BYTES, _detect_encoding, _dialect
from .xml_null_export import COMMENTS, decode_value, verify_null_aware_collection_table
from .xml_population_matrix import population_declaration, verify_population_manifest, discover_collection_manifest, POPULATION_METADATA, LINK_COLUMNS
from .xml_relational_export import RECORD_ID, OUTPUT_ID, PARENT_ID


class MatrixSourceError(ValueError):
    """A source cannot safely be represented as a complete matrix."""


class MatrixSourceChanged(MatrixSourceError):
    """The requested owner revision is no longer current."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _regular_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise MatrixSourceError('Matrix source and manifest must be regular local files, not symlinks')
    return path.read_bytes()


def _discover_manifest(source: Path) -> Path | None:
    try:
        return discover_collection_manifest(source)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise MatrixSourceError(f'Invalid collection manifest: {exc}') from exc


def _contract():
    try:
        from pah_shared import validate_snapshot, matrix_workbench_preview
        # 05A must be installed, not just the original workbench foundation.
        from pah_shared import MATRIX_NULL_ENCODING_SCHEMA  # noqa: F401
    except ImportError as exc:
        raise MatrixSourceError('Universal matrix requires PAH_Shared DATA-MATRIX-05A or later') from exc
    return validate_snapshot, matrix_workbench_preview


def resolve_matrix_source(path: str | Path, *, expected_source: dict | None = None,
                          collection_manifest: str | Path | None = None,
                          header_mode: str = "auto") -> dict:
    """Resolve a trusted owner-selected CSV/TSV into a complete Shared snapshot.

    ``path`` and optional child ``collection_manifest`` must be resolved by the
    caller's existing authorization mechanism, never taken from a preview body.
    Ordinary files use the existing Data Lab dialect/header detection; verified
    XML exports use their declared headers and delimiter. Ordinary blank cells
    remain empty text, and generic token spellings are not reinterpreted.
    IDs are deterministic within a source revision, not claimed as business keys
    across externally rewritten files. No page, sample, or filter drops rows.
    """
    if header_mode not in {"auto", "present", "absent"}:
        raise MatrixSourceError("Header mode must be auto, present or absent")
    validate, _ = _contract()
    selected = Path(path).expanduser().absolute()
    if selected.suffix.lower() not in ('.csv', '.tsv'):
        raise MatrixSourceError('Universal matrix requires a local CSV or TSV source')
    if selected.is_symlink():
        raise MatrixSourceError('Matrix source must not be a symlink')
    source = selected.resolve()
    from .matrix_registration import has_matrix_manifest, read_registered_matrix_binding
    if has_matrix_manifest(source):
        if header_mode == "absent":
            raise MatrixSourceError("Registered matrices require their declared header")
        if collection_manifest is not None or _discover_manifest(source) is not None:
            raise MatrixSourceError('Conflicting matrix and collection manifests')
        try:
            decoded, manifest, manifest_sha, provenance_sha = read_registered_matrix_binding(source)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise MatrixSourceChanged('Registered matrix is unavailable or changed') from exc
        artifact_id = 'matrix-file:sha256:' + _sha(str(source).encode('utf-8'))
        identity = {'owner': 'ml_lab', 'artifact_id': artifact_id,
                    'revision': 'sha256:' + _sha((artifact_id + manifest['sha256'] + manifest_sha + (provenance_sha or '')).encode()),
                    'file_sha256': manifest['sha256'], 'collection_manifest_sha256': None,
                    'matrix_manifest_sha256': manifest_sha, 'provenance_sha256': provenance_sha, 'has_header': True}
        if expected_source is not None and expected_source != identity:
            raise MatrixSourceChanged('Registered matrix revision changed; reopen workbench')
        return validate({'schema_version': '1.0', 'data_scope': 'complete', 'source': identity,
                         'columns': decoded['columns'], 'rows': decoded['rows'],
                         **({'xml_population_origin': manifest['xml_population_origin']} if 'xml_population_origin' in manifest else {}),
                         'capabilities': {'edit': False, 'select': True, 'export': True, 'transform': True}})
    if expected_source is not None and expected_source.get('matrix_manifest_sha256'):
        raise MatrixSourceChanged('Registered matrix manifest is missing')
    raw = _regular_bytes(source)
    byte_sha = _sha(raw)
    if expected_source is not None and (not isinstance(expected_source, dict) or
            expected_source.get('file_sha256') != byte_sha):
        raise MatrixSourceChanged('Matrix source revision changed; reopen workbench')
    manifest_path = (Path(collection_manifest).expanduser().absolute() if collection_manifest is not None
                     else _discover_manifest(source))
    has_manifest = manifest_path is not None
    manifest_sha = None
    declared = None
    population = None
    event_binding = None
    if expected_source is not None and bool(expected_source.get('collection_manifest_sha256')) != has_manifest:
        raise MatrixSourceChanged('Collection manifest binding changed; reopen workbench')
    if has_manifest:
        if header_mode == "absent":
            raise MatrixSourceError("XML collection tables require their declared header")
        manifest_raw = _regular_bytes(manifest_path)
        manifest_sha = _sha(manifest_raw)
        if expected_source is not None and expected_source.get('collection_manifest_sha256') != manifest_sha:
            raise MatrixSourceChanged('Collection manifest revision changed; reopen workbench')
        # Bind the verified declaration to the captured manifest, not a later read.
        try:
            captured = json.loads(manifest_raw.decode('utf-8'))
            if not isinstance(captured, dict) or not isinstance(captured.get('child_datasets', []), list):
                raise MatrixSourceError('Invalid collection manifest structure')
            entries = [captured.get('main_dataset'), *captured.get('child_datasets', [])]
            declared = verify_null_aware_collection_table(source, manifest=manifest_path)
        except (AttributeError, KeyError, TypeError, UnicodeError, ValueError) as exc:
            raise MatrixSourceError(f'Invalid collection manifest: {exc}') from exc
        if [item for item in entries if isinstance(item, dict) and item.get('path') == str(source)] != [declared]:
            raise MatrixSourceChanged('Collection manifest changed while resolving matrix')
        if declared.get('sha256') != byte_sha:
            raise MatrixSourceChanged('Collection table changed while resolving matrix')
        population = population_declaration(captured, declared)
        if population:
            event_binding = verify_population_manifest(manifest_path, captured)
        encoding = 'utf-8'
        dialect = {'delimiter': '\t' if source.suffix.lower() == '.tsv' else ',', 'quotechar': '"'}
        has_header = True
    else:
        encoding, _ = _detect_encoding(raw[:_SAMPLE_BYTES])
        if b'\x00' in raw and encoding != 'utf-16':
            raise MatrixSourceError('NUL bytes in delimited source')
        dialect, has_header, _ = _dialect(raw[:_SAMPLE_BYTES].decode(encoding, errors='replace'), source.suffix.lower(),
                                              header_mode=header_mode)
    artifact_id = 'matrix-file:sha256:' + _sha(str(source).encode('utf-8'))
    revision = _sha(json.dumps({'contract': 'ml-lab.matrix-owner@1', 'artifact': artifact_id, 'file': byte_sha,
                                'manifest': manifest_sha, 'encoding': encoding,
                                'dialect': dialect, 'header': has_header},
                               sort_keys=True, separators=(',', ':')).encode('utf-8'))
    identity = {'owner': 'ml_lab', 'artifact_id': artifact_id, 'revision': 'sha256:' + revision,
                'file_sha256': byte_sha, 'collection_manifest_sha256': manifest_sha,
                'has_header': has_header}
    if population:
        identity['collection_population'] = population['name']
    if expected_source is not None and identity != expected_source:
        raise MatrixSourceChanged('Matrix source identity or revision changed; reopen workbench')
    try:
        reader = csv.reader(io.StringIO(raw.decode(encoding), newline=''), strict=True, **dialect)
        first = next(reader, None)
        if not first:
            raise MatrixSourceError('Matrix source has no columns')
        titles = first if has_header else [f'column_{i}' for i in range(1, len(first) + 1)]
        if any(not title.strip() or '\x00' in title for title in titles) or len(set(titles)) != len(titles):
            raise MatrixSourceError('Matrix requires nonempty, unique column names')
        if declared is not None and titles != declared.get('columns'):
            raise MatrixSourceChanged('Collection header changed while resolving matrix')
        columns = [{'id': f'c:{revision}:{i}', 'title': title, 'kind': 'text'}
                   for i, title in enumerate(titles)]
        rows = []
        links = []

        def append(values):
            if len(values) != len(columns) or any('\x00' in value for value in values):
                raise MatrixSourceError(f'Invalid source record {len(rows) + 1}; no rows were skipped')
            if declared is not None:
                values = [value if title == COMMENTS else decode_value(value)
                          for title, value in zip(titles, values)]
            row_id = f'r:{revision}:{len(rows) + 1}'
            if population:
                by_title = dict(zip(titles, values))
                row_id = by_title.get(OUTPUT_ID if population['name'] == 'main' else RECORD_ID)
                record = by_title.get(RECORD_ID)
                parent = by_title.get(PARENT_ID)
                if not row_id or not record or not by_title.get('__source_file') or (population['name'] != 'main' and not parent):
                    raise MatrixSourceError('Missing collection occurrence identity')
                links.append({'row_id': row_id, 'record_id': record, 'parent_record_id': parent,
                              'source_file': by_title.get('__source_file')})
            rows.append({'id': row_id, 'values': {col['id']: value for col, value in zip(columns, values)}})

        if not has_header:
            append(first)
        for record in reader:
            append(record)
    except (csv.Error, UnicodeError) as exc:
        raise MatrixSourceError('Malformed delimited matrix source') from exc
    if declared is not None and len(rows) != declared.get('row_count'):
        raise MatrixSourceError('Collection row count differs from recorded export')
    # Recheck both files after parsing. Never combine observations from a
    # different revision with the identity recorded before parsing.
    if _sha(_regular_bytes(source)) != byte_sha:
        raise MatrixSourceChanged('Matrix source changed during resolution')
    if has_manifest:
        if _sha(_regular_bytes(manifest_path)) != manifest_sha:
            raise MatrixSourceChanged('Collection manifest changed during resolution')
    if collection_manifest is None and _discover_manifest(source) != manifest_path:
        raise MatrixSourceChanged('Collection manifest binding changed during resolution')
    origin = None
    if population:
        if _regular_bytes(event_binding[0]) != event_binding[1]:
            raise MatrixSourceChanged('Collection provenance changed during resolution')
        origin = {'manifest_path': str(manifest_path), 'manifest_sha256': manifest_sha,
                  'population': population, 'links': links,
                  'link_column_ids': [c['id'] for c in columns if c['title'] in LINK_COLUMNS]}
    return validate({'schema_version': '1.0', 'data_scope': 'complete', 'source': identity,
                     'columns': columns, 'rows': rows,
                     **({'xml_population_origin': origin} if origin else {}),
                     'capabilities': {'edit': False, 'select': True, 'export': True, 'transform': True}})


def _validate_population_operations(snapshot, operations):
    origin = snapshot.get('xml_population_origin')
    if not origin or not isinstance(operations, list):
        return
    protected = set(origin['link_column_ids'])
    for operation in operations:
        if isinstance(operation, dict) and operation.get('op') == 'set_cells':
            for edit in operation.get('edits', []):
                if isinstance(edit, dict) and edit.get('column_id') in protected:
                    raise MatrixSourceError('Original collection occurrence links are read-only')


def preview_owned_matrix(path: str | Path, request: dict | None = None, *,
                         collection_manifest: str | Path | None = None,
                         expected_file_sha256: str | None = None, header_mode: str = "auto") -> dict:
    """Initial preview or replay against a fresh complete owner snapshot.

    Only the Shared preview request contract is accepted; in particular the
    client cannot supply a path, source snapshot, or arbitrary observation set.
    """
    _, preview = _contract()
    if request is not None:
        if not isinstance(request, dict) or set(request) != {'source', 'operations', 'page', 'page_size'}:
            raise MatrixSourceError('Invalid owner matrix preview request')
        if not isinstance(request['source'], dict):
            raise MatrixSourceError('An exact owner matrix source identity is required')
    snapshot = resolve_matrix_source(path, expected_source=None if request is None else request['source'],
                                     collection_manifest=collection_manifest, header_mode=header_mode)
    if expected_file_sha256 is not None and snapshot['source']['file_sha256'] != expected_file_sha256:
        raise MatrixSourceChanged('Matrix source changed; reopen the source page')
    if request is None:
        request = {'source': snapshot['source'], 'operations': [], 'page': 0, 'page_size': 50}
    from .matrix_profile import profile_matrix_snapshot
    _validate_population_operations(snapshot, request['operations'])
    return preview(snapshot, request, profile_builder=profile_matrix_snapshot)


def finalize_owned_matrix(path: str | Path, request: dict, *, collection_manifest=None, header_mode: str = "auto") -> dict:
    """Read-only exchange with the same scientific metadata as publication."""
    from .matrix_exchange import export_working_matrix
    if (not isinstance(request, dict) or set(request) !=
            {'source', 'working_source', 'operations', 'column_ids', 'row_ids', 'format'}
            or not isinstance(request['source'], dict) or request['row_ids'] is not None
            or not isinstance(request['column_ids'], list) or not request['column_ids']):
        raise MatrixSourceError('Finalization requires an explicit column layout and all source rows')
    snapshot = resolve_matrix_source(path, expected_source=request['source'],
                                     collection_manifest=collection_manifest, header_mode=header_mode)
    _validate_population_operations(snapshot, request['operations'])
    result = export_working_matrix(snapshot, request)
    # Both download and project publication must preserve metadata exclusions
    # by stable ID, including after column renames or layout changes.
    from ml_lab.experiments.datasets import automatic_predictor_metadata
    reserved = (POPULATION_METADATA if snapshot['source'].get('collection_manifest_sha256')
                else automatic_predictor_metadata(path))
    metadata_ids = {c['id'] for c in snapshot['columns'] if c['title'] in reserved}
    result['manifest']['predictor_metadata_ids'] = [
        c['id'] for c in result['manifest']['columns'] if c['id'] in metadata_ids]
    if snapshot.get('xml_population_origin'):
        result['manifest']['xml_population_origin'] = snapshot['xml_population_origin']
    resolve_matrix_source(path, expected_source=request['source'],
                          collection_manifest=collection_manifest, header_mode=header_mode)
    return result


def resolve_selected_matrix(store, selection: dict, *, expected_source: dict | None = None) -> dict:
    """Resolve an existing pinned project dataset; do not create a registry.

    Selection and provenance are revalidated using the experiment owner. A raw
    matrix must agree with the selection's shape, rather than silently dropping
    rows to mimic a dataframe parser's missing-value or blank-line behavior.
    """
    from ml_lab.experiments.datasets import verify_selection, _project_file, DatasetSelectionError
    try:
        verified = verify_selection(store, selection)
        path, _ = _project_file(store, verified['path'])
    except DatasetSelectionError as exc:
        raise MatrixSourceChanged('Selected dataset is stale or unavailable; reselect in Data') from exc
    snapshot = resolve_matrix_source(path, expected_source=expected_source)
    pin = verified.get('collection_manifest')
    matrix_pin = verified.get('matrix_manifest')
    if matrix_pin:
        if snapshot['source'].get('matrix_manifest_sha256') != matrix_pin['sha256']:
            raise MatrixSourceChanged('Selected matrix manifest changed')
        if snapshot['source'].get('provenance_sha256') != (verified.get('provenance') or {}).get('sha256'):
            raise MatrixSourceChanged('Selected matrix provenance changed')
    if (snapshot['source']['file_sha256'] != verified['sha256'] or
            (pin and snapshot['source']['collection_manifest_sha256'] != pin['sha256'])):
        raise MatrixSourceChanged('Selected dataset or collection manifest changed')
    if (len(snapshot['rows']) != verified['rows'] or
            [c['title'] for c in snapshot['columns']] != verified['column_names']):
        raise MatrixSourceError('Raw matrix shape differs from the pinned dataset; resolve intake ambiguity first')
    return snapshot
