"""Explicit, project-scoped single-file sources for Structured Uncertainty.

Only reads from the configured project root; no uploads, remote access,
background conversion, SQLite writes, or inferred probabilistic edges.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
from itertools import islice
from pathlib import Path
import json

from ml_lab.structured import CONTRACT_SCHEMA, StructuredContractError, StructuredObject

SUPPORTED_SUFFIXES = frozenset({'.json', '.xml', '.csv', '.tsv'})


def project_source(root, path):
    """Resolve and normalize project-local paths; reject every symlink component."""
    root = Path(root).resolve()
    if not isinstance(path, str) or not path.strip():
        raise StructuredContractError('Choose an existing file from this project.')
    submitted = Path(path.strip()).expanduser()
    try:
        relative = submitted.relative_to(root) if submitted.is_absolute() else submitted
    except ValueError as exc:
        raise StructuredContractError('File must be inside the configured ML_Lab project directory.') from exc
    if not relative.parts or any(part in ('..', '.') for part in relative.parts):
        raise StructuredContractError('source must be project-relative or a local path inside the project directory.')
    if relative.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise StructuredContractError('Supported single-file sources: .json, .xml, .csv, .tsv.')
    for depth in range(1, len(relative.parts) + 1):
        if root.joinpath(*relative.parts[:depth]).is_symlink():
            raise StructuredContractError('symlink source paths are not allowed.')
    selected = root / relative
    if not selected.resolve().is_relative_to(root) or not selected.is_file():
        raise StructuredContractError('Source is not a readable file in this project.')
    return selected, relative.as_posix()


def browse_project_files(root, *, max_files=None, max_directories=None, max_entries=None, max_depth=None):
    """On-demand project inventory; never descend into symlinked folders."""
    root = Path(root).resolve()
    exclude = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', '.mypy_cache',
               '.pytest_cache', '.tox', 'dist', 'build'}
    result, dirs_seen, entries_seen = [], 0, 0
    queue = [(root, 0)]
    while queue and (max_files is None or len(result) < max_files) and (max_directories is None or dirs_seen < max_directories) and (max_entries is None or entries_seen < max_entries):
        directory, depth = queue.pop(0)
        dirs_seen += 1
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan if max_entries is None else islice(scan, max_entries - entries_seen),
                                 key=lambda item: item.name.casefold())
        except OSError:
            continue
        for entry in entries:
            entries_seen += 1
            if max_entries is not None and entries_seen > max_entries:
                break
            if entry.is_symlink():
                continue
            try:
                if entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in SUPPORTED_SUFFIXES:
                    result.append(Path(entry.path).relative_to(root).as_posix())
                    if max_files is not None and len(result) >= max_files:
                        break
                elif entry.is_dir(follow_symlinks=False) and (max_depth is None or depth < max_depth) and entry.name not in exclude and not entry.name.startswith('.'):
                    queue.append((Path(entry.path), depth + 1))
            except OSError:
                continue
    return tuple(result)


def delimited_to_structured(raw: bytes, *, relative_path: str, sha256: str, delimiter: str, header_policy: str = 'auto'):
    """A table has explicit column nodes and aligned *record* rows.

    Preserve CSV cells as strings (including numeric-looking identifiers); never
    infer sampling independence, numeric types, missingness or source dependencies.
    """
    if b'\x00' in raw:
        raise StructuredContractError('Delimited source contains NUL bytes.')
    try:
        data = raw.decode('utf-8-sig')
        reader = csv.reader(io.StringIO(data, newline=''), delimiter=delimiter, strict=True)
        headers = next(reader, None)
        if not headers or any(not name.strip() for name in headers) or len(headers) != len(set(headers)):
            raise StructuredContractError('CSV/TSV requires a nonempty, unique header for every column.')
        from .header_hierarchy import header_topology
        nodes, edges, bindings, resolved_policy, path_warnings = header_topology(
            headers, table_name=Path(relative_path).name, policy=header_policy)
        observations = []
        for i, row in enumerate(reader, start=1):
            if len(row) != len(headers):
                raise StructuredContractError(f'CSV/TSV line {reader.line_num}: expected {len(headers)} columns; got {len(row)}.')
            observations.append({'observation_id': f'row:{i}',
                                 'values': {name: {'status': 'empty' if value == '' else 'present',
                                                   'value': value}
                                            for name, value in zip(headers, row)},
                                 'source_ref': {'line': reader.line_num}})
    except (UnicodeError, csv.Error) as exc:
        raise StructuredContractError(f'Invalid UTF-8 CSV/TSV: {exc}') from exc
    obj = StructuredObject.from_dict({
        'schema': CONTRACT_SCHEMA, 'topology': {'kind': 'tree'},
        'nodes': nodes, 'edges': edges, 'observation_unit': 'record',
        'observations': observations,
        'provenance': {'adapter': 'delimited-file@1', 'source_path': relative_path,
                       'source_sha256': sha256,
                       'column_policy': 'header_names_exact',
                       **({'header_policy': resolved_policy,
                           'topology_policy': 'header_encoded_hierarchy',
                           'column_bindings': bindings} if resolved_policy != 'flat' else {}),
                       'cell_policy': 'strings; empty is not automatically missing',
                       'sampling_independence': 'unasserted'},
    })
    return obj, [
        'CSV/TSV values were preserved as strings, not inferred as numeric types.',
        'Empty CSV/TSV fields remain empty cells; sampling independence is not asserted.',
        'The structural edges describe header layout, not statistical dependency.',
        *path_warnings,
    ], []


def xml_collection_manifest_to_structured(root, manifest_path: Path, relative_path: str, manifest: dict,
                                          *, manifest_sha256: str, max_source_bytes: int | None = None):
    """Reopen a C5/C7 XML export by its manifest, with verified aligned records.

    The manifest is *not* an observation population. Its sibling CSV/TSV is the
    recorded population. Never follow the manifest's absolute ``path`` field:
    it may refer to an old project location or an unrelated file.
    """
    from ml_lab.data.xml_null_export import (
        COMMENTS, SCHEMA as NULL_SCHEMA, decode_value, encoding_manifest,
    )

    if not isinstance(manifest, dict) or manifest.get('schema') != 'ml-lab.xml-collection-materialization@1':
        raise StructuredContractError('Not a supported XML collection export manifest.')
    if not relative_path.endswith(('.csv.collection.json', '.tsv.collection.json')):
        raise StructuredContractError('XML collection manifest must accompany a .csv or .tsv output.')
    dataset_relative = relative_path.removesuffix('.collection.json')
    table, verified_relative = project_source(root, dataset_relative)
    if table.parent != manifest_path.parent:
        raise StructuredContractError('XML collection table must be beside its manifest.')
    if max_source_bytes is not None and table.stat().st_size > max_source_bytes:
        raise StructuredContractError('XML collection table exceeds ML_LAB_STRUCTURED_MAX_SOURCE_BYTES.')
    dataset = manifest.get('main_dataset')
    if not isinstance(dataset, dict) or not isinstance(dataset.get('path'), str) or (
        Path(dataset['path']).name != table.name
    ):
        raise StructuredContractError('XML collection manifest does not identify its sibling main dataset.')
    if not isinstance(dataset.get('sha256'), str) or len(dataset['sha256']) != 64 or any(ch not in '0123456789abcdef' for ch in dataset['sha256']):
        raise StructuredContractError('XML collection manifest lacks a valid dataset checksum.')
    encoding = dataset.get('null_encoding')
    expected_encoding = encoding_manifest()
    if (not isinstance(dataset.get('columns'), list) or not isinstance(encoding, dict)
            or any(encoding.get(key) != expected_encoding[key] for key in
                   ('schema', 'null_token', 'empty_string_token', 'escape_prefix',
                    'comments_column', 'comments_format'))):
        raise StructuredContractError('XML collection manifest lacks its lossless null encoding contract.')
    # The sibling filename is authoritative for file access. The manifest's
    # original absolute path is descriptive, allowing an exported collection to
    # be moved intact to a new project directory. Check schema, bytes and rows.
    def digest_file() -> str:
        digest = hashlib.sha256()
        with table.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    if digest_file() != dataset['sha256']:
        raise StructuredContractError('XML collection table checksum differs from its manifest (changed or stale export).')
    columns = dataset['columns']
    if (not columns or not all(isinstance(x, str) and x for x in columns)
            or len(columns) != len(set(columns)) or COMMENTS not in columns):
        raise StructuredContractError('Invalid XML collection output column identities.')
    # Lineage is preserved per record but is not an XML measured variable.
    from ml_lab.data.xml_relational_export import METADATA
    lineage = {COMMENTS, '__source_file', '__source_row', '__parent_record', *METADATA}
    observed_columns = [name for name in columns if name not in lineage]
    if not observed_columns:
        raise StructuredContractError('XML collection contains no observation columns.')
    expected_count = dataset.get('row_count')
    if type(expected_count) is not int or expected_count < 1:
        raise StructuredContractError('XML collection manifest has no aligned records.')
    try:
        with table.open('r', encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t' if table.suffix.lower() == '.tsv' else ',',
                                    restkey='__unexpected_fields__', strict=True)
            if reader.fieldnames != columns:
                raise StructuredContractError('XML collection CSV/TSV header differs from its manifest.')
            rows = []
            for record in reader:
                if '__unexpected_fields__' in record or any(value is None for value in record.values()):
                    raise StructuredContractError(f'XML collection row {len(rows) + 1} has inconsistent columns.')
                rows.append({name: (record[name] if name == COMMENTS else decode_value(record[name]))
                             for name in columns})
    except (OSError, UnicodeError, csv.Error) as exc:
        raise StructuredContractError(f'Cannot read verified XML collection table: {exc}') from exc
    if len(rows) != expected_count or digest_file() != dataset['sha256']:
        raise StructuredContractError('XML collection row count or checksum changed during read.')
    nodes = [{'id': 'table', 'kind': 'table', 'label': table.name,
              'attributes': {'source_type': 'verified_xml_collection'}}]
    edges = []
    for index, name in enumerate(observed_columns):
        node_id = f'column:{index}'
        nodes.append({'id': node_id, 'kind': 'column', 'label': name,
                      'attributes': {'column': name, 'column_index': index}})
        edges.append({'id': f'edge:{index}', 'kind': 'has_column',
                      'source_id': 'table', 'target_id': node_id, 'ordinal': index})
    observations = []
    for index, record in enumerate(rows, 1):
        # The Comments JSON encodes *per-column* XML missingness reasons.
        comments = record.get(COMMENTS, '')
        try:
            reasons = json.loads(comments) if comments else {}
        except (ValueError, TypeError) as exc:
            raise StructuredContractError(f'XML collection row {index}: invalid Comments JSON') from exc
        if (not isinstance(reasons, dict) or not set(reasons) <= set(observed_columns)
                or any(reason not in expected_encoding['reason_codes'] for reason in reasons.values())):
            raise StructuredContractError(f'XML collection row {index}: invalid null-reason mapping')
        values = {}
        for name in observed_columns:
            value = record[name]
            if value is not None and name in reasons:
                raise StructuredContractError(f'XML collection row {index}: null reason on present field {name!r}')
            if value is None:
                reason = reasons.get(name, 'unresolved_null')
                status = 'explicit_null' if reason == 'explicit_xsi_nil' else (
                    'unknown' if reason == 'unresolved_null' else 'missing')
                values[name] = {'status': status, 'value': None, 'source_reason': reason}
            elif value == '':
                values[name] = {'status': 'empty', 'value': ''}
            else:
                values[name] = {'status': 'present', 'value': value}
        observations.append({'observation_id': f'row:{index}', 'values': values,
                             'source_ref': {'table': verified_relative,
                                            'source_file': record.get('__source_file'),
                                            'source_row': record.get('__source_row')}})
    obj = StructuredObject.from_dict({
        'schema': CONTRACT_SCHEMA, 'topology': {'kind': 'tree'},
        'nodes': nodes, 'edges': edges, 'observation_unit': 'record',
        'observations': observations,
        'provenance': {'adapter': 'verified-xml-collection@1',
                       'manifest_path': relative_path,
                       'manifest_sha256': manifest_sha256,
                       'dataset_path': verified_relative,
                       'dataset_sha256': dataset['sha256'],
                       'column_policy': 'exact recorded collection headers',
                       'cell_policy': 'verified lossless XML null/empty encoding',
                       'sampling_independence': 'unasserted',
                       'topology_policy': 'export table columns, NOT inferred XML ancestry'},
    })
    warnings = [
        'Opened the XML collection manifest and SHA-256 verified its companion table.',
        'Aligned rows are extracted records; multiple records can originate from one XML file.',
        'XML null/empty distinctions and per-field missingness reasons are retained.',
        'Source-file and source-row identifiers are preserved as record provenance, not measured XML variables.',
        'Displayed table-column hierarchy is NOT the original nested XML hierarchy; no source ancestry was inferred.',
        'Separate child tables and joined repeated XML values are not silently treated as independent observation rows.',
        'With a small collection, MI/CMI estimates may be exploratory or unsupported.',
    ]
    if len(rows) < 5:
        warnings.append(
            f'Only {len(rows)} aligned rows: the network defaults to a 5-row minimum. '
            'Lower the minimum explicitly only for exploratory analysis; four XML files do not imply four independent samples.'
        )
    return obj, warnings, []


def registered_matrix_to_structured(path: Path, *, relative_path: str, sha256: str,
                                    header_policy: str = 'auto', max_source_bytes=None):
    """Use verified typed observations, not the encoded CSV token spellings.

    Retain source row identities and exact matrix column bindings. Header
    topology is optional and describes only selected column names, not recovered
    original XML occurrence/population relationships.
    """
    from ml_lab.data.matrix_registration import matrix_manifest_path, read_registered_matrix_binding
    from .header_hierarchy import header_topology
    try:
        sidecar = matrix_manifest_path(path)
        if max_source_bytes is not None and sidecar.stat().st_size > max_source_bytes:
            raise ValueError('Matrix manifest exceeds configured source byte limit')
        decoded, manifest, digest, lineage_digest = read_registered_matrix_binding(path)
        if manifest['sha256'] != sha256:
            raise ValueError('Matrix table changed during intake')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise StructuredContractError(f'Cannot open verified matrix publication: {exc}') from exc
    metadata = set(manifest.get('predictor_metadata_ids', []))
    measured = [c for c in decoded['columns'] if c['id'] not in metadata]
    if not measured:
        raise StructuredContractError('Matrix contains no measured observation columns')
    by_title = {c['title']: c for c in measured}
    nodes, edges, bindings, policy, warnings = header_topology(
        list(by_title), table_name=path.name, policy=header_policy)
    for node in nodes:
        col = by_title.get(node.get('attributes', {}).get('column'))
        if col is not None:
            node['attributes'].update(matrix_column_id=col['id'], storage_kind=col['kind'],
                                      statistical_type=col.get('statistical_type', 'unspecified'))
            if 'unit' in col:
                node['attributes']['unit'] = col['unit']
    def cell(values, cid):
        if cid not in values:
            return {'status': 'missing', 'value': None, 'source_reason': 'absent_matrix_cell'}
        value = values[cid]
        return {'status': 'explicit_null' if value is None else 'empty' if value == '' else 'present',
                'value': value}
    observations = [{'observation_id': row['id'],
                     'values': {c['title']: cell(row['values'], c['id']) for c in measured},
                     'source_ref': {'table': relative_path, 'matrix_row_id': row['id'],
                                    'matrix_metadata': {c['id']: cell(row['values'], c['id'])
                                                        for c in decoded['columns'] if c['id'] in metadata}}}
                    for row in decoded['rows']]
    obj = StructuredObject.from_dict({
        'schema': CONTRACT_SCHEMA, 'topology': {'kind': 'tree'}, 'nodes': nodes, 'edges': edges,
        'observation_unit': 'record', 'observations': observations,
        'provenance': {'adapter': 'verified-universal-matrix@1', 'source_path': relative_path,
                       'source_sha256': sha256, 'matrix_manifest_sha256': digest,
                       'matrix_provenance_sha256': lineage_digest,
                       'matrix_columns': decoded['columns'], 'predictor_metadata_ids': sorted(metadata),
                       'header_policy': policy, 'column_bindings': bindings,
                       'topology_policy': 'header_encoded_hierarchy' if policy != 'flat' else 'flat_table',
                       'sampling_independence': 'unasserted',
                       'cell_policy': 'verified typed cells; absent, explicit null and empty remain distinct'},
    })
    return obj, ['Verified matrix manifest and exact observation identities; source metadata is not a measured variable.',
                 'No original XML ancestry or independent sampling is inferred from a finalized table.',
                 'Text storage remains text; numeric binning requires explicit numeric observations.', *warnings], []
