"""Read-only consumer of Code Analyzer's published structured-export@1 format.

No producer imports, repository inspection, database access or execution.
The ZIP is never extracted by member paths. Hashes establish consistency, not
producer authenticity or the current state of the originating repository.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from ..contracts import CONTRACT_SCHEMA, StructuredContractError
from ..object import StructuredObject
from .registry import AdaptationResult

SCHEMA = 'code-analyzer.structured-export@1'
SNAPSHOT_SCHEMA = 'code-analyzer.analysis-snapshot@1'
LENSES = ('ast_graph_view', 'source_sequence_view', 'graph_view', 'control_flow_view')
FILE_COLUMNS = ['source_id', 'language', 'file_status', 'relationship_count', 'diagnostic_count',
                *(f'{lens}_{kind}' for lens in LENSES for kind in ('nodes', 'edges'))]
GRAPH_COLUMNS = ['lens', 'nodes', 'edges']
FORMATS = {**dict.fromkeys(('snapshot.json', 'source_manifest.json', 'metrics.json'), 'json'),
           **dict.fromkeys(('sources.jsonl', 'graph_nodes.jsonl', 'graph_edges.jsonl',
                            'relationships.jsonl', 'relationship_targets.jsonl',
                            'relationship_facets.jsonl', 'diagnostics.jsonl'), 'jsonl'),
           'file_metrics.csv': 'csv', 'graph_metrics.csv': 'csv'}

OPTIONAL_FORMATS = {'comments.jsonl': 'jsonl'}


def _require(condition, message):
    if not condition:
        raise StructuredContractError(message)


def _digest(value):
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    h = hashlib.sha256()
    for chunk in encoder.iterencode(value):
        h.update(chunk.encode('ascii'))
    return h.hexdigest()


def _strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'duplicate JSON field: ' + key)
            result[key] = value
        return result
    def constant(value):
        raise StructuredContractError('nonfinite JSON constant: ' + value)
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)


def _hex(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _graphs(group):
    return {'system': group['system_graph'], **group['graphs']}


def _verify_snapshot(group, manifest):
    _require(group['schema'] == 'code-analyzer.group-analysis@1', 'unsupported group schema')
    _require('source_index' not in group, 'unexpected operational index in sealed snapshot')
    parts = [{'kind': 'section', 'key': k, 'sha256': _digest(group[k])}
             for k in sorted(group) if k not in ('analysis_snapshot', 'files')]
    parts.extend({'kind': 'file', 'key': str(i), 'sha256': _digest(row)}
                 for i, row in enumerate(group['files']))
    body = {'schema': SNAPSHOT_SCHEMA, 'analysis_revision': group['analysis_revision'],
            'repository_id': group['repository_id'], 'selection_id': group['manifest']['selection_id'],
            'complete': group['complete'], 'atomic_snapshot': False, 'parts': parts}
    _require(group['analysis_snapshot'] == {**body, 'snapshot_id': _digest(body)}, 'snapshot seal mismatch')
    for key in ('analysis_revision', 'repository_id', 'selection_id', 'complete', 'atomic_snapshot'):
        _require(manifest[key] == body[key], 'manifest snapshot identity mismatch: ' + key)
    _require(manifest['snapshot_id'] == _digest(body), 'snapshot ID mismatch')
    _require(manifest['scope'] == group['manifest']['scope'], 'scope mismatch')
    revision = _digest([SNAPSHOT_SCHEMA, 'code-analyzer.group-revision@2', group['repository_id'],
                        group['manifest'], group['scan_options'], group['dialect'], group['cross_file_policy'],
                        group['membership_current'], [p['sha256'] for p in parts if p['kind'] == 'file']])
    _require(revision == group['analysis_revision'], 'source revision mismatch')
    _require(group['relationship_evidence']['analysis_revision'] == revision, 'relationship revision mismatch')
    _require(set(group['graphs']) <= set(LENSES), 'unsupported graph lens')
    source_ids = [r['source_id'] for r in group['files']]
    _require(len(source_ids) == len(set(source_ids)), 'duplicate source identity')
    for entry in _graphs(group).values():
        view = entry['graph_view']
        _require(view['schema'] == 'pah-shared.graph-view@1' and view['source_revision'] == revision,
                 'graph schema or revision mismatch')
        nodes = [n['id'] for n in view['nodes']]
        edges = [e['id'] for e in view['edges']]
        mapped = [e['id'] for e in entry['evidence']]
        _require(len(set(nodes + edges)) == len(nodes + edges) and len(mapped) == len(set(mapped))
                 and set(mapped) == set(nodes + edges), 'invalid graph identities or evidence coverage')
        node_ids = set(nodes)
        _require(all(e['source'] in node_ids and e['target'] in node_ids and e['directed'] is True
                     for e in view['edges']), 'invalid graph endpoint or direction')


def _expected_lines(group, name):
    records = group['relationship_evidence']['records']
    if name == 'sources.jsonl':
        yield from ({k: v for k, v in r.items() if k != 'analysis'} for r in group['files'])
    elif name in ('graph_nodes.jsonl', 'graph_edges.jsonl'):
        collection = 'nodes' if name == 'graph_nodes.jsonl' else 'edges'
        for lens, entry in [('system', group['system_graph']), *sorted(group['graphs'].items())]:
            mapping = {r['id']: r for r in entry['evidence']}
            for record in entry['graph_view'][collection]:
                yield {'lens': lens, 'id': record['id'], 'record': record, 'evidence': mapping[record['id']]}
    elif name == 'relationships.jsonl':
        yield from records
    elif name == 'relationship_targets.jsonl':
        yield from ({'relationship_id': r['id'], 'ordinal': i, 'target': t}
                    for r in records for i, t in enumerate(r['targets']))
    elif name == 'relationship_facets.jsonl':
        yield from ({'relationship_id': r['id'], 'facet': f}
                    for r in records for f in sorted(set(r['facets'])))
    elif name == 'comments.jsonl':
        for row in group['files']:
            if not row['path'].lower().endswith('.as'):
                continue
            artifact = row.get('analysis', {}).get('snapshot', {}).get('provider_artifact', {})
            view = artifact.get('comment_export_records', artifact.get('standard_comment_records', artifact.get('comment_candidates')))
            if not isinstance(view, dict) or not isinstance(view.get('records'), list):
                continue
            for i, record in enumerate(view['records']):
                yield {'source_id': row['source_id'], 'path': row['path'],
                       'source_sha256': row.get('source_sha256'), 'ordinal': i, 'comment': record}
    elif name == 'diagnostics.jsonl':
        for row in group['files']:
            artifact = row.get('analysis', {}).get('snapshot', {}).get('provider_artifact', {})
            for i, detail in enumerate(artifact.get('diagnostics', [])):
                yield {'source_id': row['source_id'], 'path': row['path'], 'source_sha256': row.get('source_sha256'),
                       'file_status': row['status'], 'ordinal': i, 'diagnostic': detail}
    else:
        raise StructuredContractError('unsupported table: ' + name)


def _file_rows(group):
    counts = Counter(r['source']['source_id'] for r in group['relationship_evidence']['records'])
    for row in group['files']:
        analysis = row.get('analysis', {})
        available = row['status'] == 'analyzed'
        artifact = analysis.get('snapshot', {}).get('provider_artifact', {})
        values = [row['source_id'], row['language'], row['status'],
                  counts[row['source_id']] if available else None,
                  len(artifact.get('diagnostics', [])) if available else None]
        for lens in LENSES:
            view = analysis.get(lens) if available else None
            values.extend((len(view['nodes']), len(view['edges'])) if view is not None else (None, None))
        yield values


class AnalysisExport:
    """Verified package bytes, with explicit selected-lens conversions.

    Use load(); construction is internal. Original ZIP remains the authoritative
    retained artifact; no source file paths from the package are opened.
    """
    def __init__(self, raw, manifest, group, tables):
        self._raw = raw
        self._manifest = manifest
        self._group = group
        self._tables = tables
        self.archive_sha256 = hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, source, *, allow_historical=False):
        _require(type(allow_historical) is bool, 'historical permission must be boolean')
        try:
            raw = source if isinstance(source, bytes) else Path(source).read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = archive.namelist()
                formats = {**FORMATS, **{k: v for k, v in OPTIONAL_FORMATS.items() if k in names}}
                _require(len(names) == len(set(names)) and set(names) == {'manifest.json', *formats},
                         'unexpected, duplicate or missing ZIP member')
                manifest = _strict(archive.read('manifest.json'))
                _require(manifest['schema'] == SCHEMA, 'unsupported structured export schema')
                _require(all(_hex(manifest[k]) for k in ('analysis_revision', 'snapshot_id', 'repository_id', 'selection_id')),
                         'invalid manifest identity')
                _require(manifest['integrity_verified'] is True and manifest['index_consistent'] is True
                         and manifest['atomic_snapshot'] is False and manifest['source_text_included'] is True
                         and manifest['encoding'] == 'UTF-8' and manifest['csv_null'] == '', 'unsupported export claims')
                _require(type(manifest['complete']) is bool and isinstance(manifest['status']['state'], str), 'invalid coverage claims')
                _require(allow_historical or (manifest['complete'] and manifest['status']['state'] == 'current'),
                         'historical or partial export requires explicit permission')
                entries = {e['path']: e for e in manifest['entries']}
                _require(len(entries) == len(manifest['entries']) and set(entries) == set(formats), 'manifest entry inventory mismatch')
                def read(name):
                    entry = entries[name]
                    value = archive.read(name)
                    _require(entry['format'] == formats[name] and type(entry['bytes']) is int
                             and entry['bytes'] == len(value) and entry['sha256'] == hashlib.sha256(value).hexdigest(),
                             'member checksum, size or format mismatch: ' + name)
                    return value
                group = _strict(read('snapshot.json'))
                _verify_snapshot(group, manifest)
                _require(_digest(_strict(read('source_manifest.json'))) == _digest(group['manifest']), 'source manifest mismatch')
                if 'comments.jsonl' in formats:
                    coverage = []
                    for row in group['files']:
                        if not row['path'].lower().endswith('.as'):
                            continue
                        artifact = row.get('analysis', {}).get('snapshot', {}).get('provider_artifact', {})
                        view = artifact.get('comment_export_records', artifact.get('standard_comment_records', artifact.get('comment_candidates')))
                        records = view.get('records') if isinstance(view, dict) else None
                        coverage.append({'source_id': row['source_id'], 'path': row['path'],
                                         'status': 'available' if isinstance(records, list) else 'unavailable',
                                         'count': len(records) if isinstance(records, list) else None})
                    _require(manifest.get('comment_coverage') == coverage, 'comment coverage differs from snapshot')
                metrics = _strict(read('metrics.json'))
                graphs = _graphs(group)
                relationships = group['relationship_evidence']['records']
                diagnostics = list(_expected_lines(group, 'diagnostics.jsonl'))
                expected_metrics = {
                    'files': dict(Counter(r['status'] for r in group['files'])),
                    'relationships': dict(Counter(r['kind'] for r in relationships)),
                    'relationship_count': len(relationships),
                    'diagnostics': {'total': len(diagnostics), 'severity': dict(Counter(
                        d['diagnostic'].get('severity', 'unknown') for d in diagnostics))},
                    'graphs': {lens: {'nodes': len(g['graph_view']['nodes']), 'edges': len(g['graph_view']['edges']),
                                      'node_kinds': dict(Counter(n['kind'] for n in g['graph_view']['nodes'])),
                                      'edge_kinds': dict(Counter(e['kind'] for e in g['graph_view']['edges']))}
                               for lens, g in graphs.items()}}
                _require(_digest(metrics) == _digest(expected_metrics), 'aggregate metrics differ from snapshot')
                for name, fmt in formats.items():
                    if fmt == 'jsonl':
                        expected = _expected_lines(group, name)
                        count = 0
                        for line in io.BytesIO(read(name)):
                            wanted = next(expected, None)
                            _require(wanted is not None and _digest(_strict(line)) == _digest(wanted), 'table differs from snapshot: ' + name)
                            count += 1
                        _require(next(expected, None) is None and type(entries[name]['records']) is int
                                 and entries[name]['records'] == count, 'table record count mismatch: ' + name)
                tables = {}
                for name, columns, expected in (
                    ('file_metrics.csv', FILE_COLUMNS, _file_rows(group)),
                    ('graph_metrics.csv', GRAPH_COLUMNS, ([lens, len(g['graph_view']['nodes']), len(g['graph_view']['edges'])]
                                                        for lens, g in sorted(graphs.items())))):
                    data = read(name)
                    rows = csv.reader(io.StringIO(data.decode('utf-8'), newline=''), strict=True)
                    _require(next(rows, None) == columns and entries[name]['columns'] == columns, 'CSV header mismatch: ' + name)
                    count = 0
                    for row in rows:
                        wanted = next(expected, None)
                        _require(wanted is not None and row == ['' if v is None else str(v) for v in wanted], 'CSV differs from snapshot: ' + name)
                        count += 1
                    _require(next(expected, None) is None and type(entries[name]['records']) is int
                             and entries[name]['records'] == count, 'CSV record count mismatch: ' + name)
                    tables[name] = data
        except StructuredContractError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, UnicodeError, OSError,
                csv.Error, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise StructuredContractError('invalid structured analysis export: ' + str(exc)) from exc
        return cls(raw, manifest, group, tables)

    @property
    def lenses(self):
        return tuple(sorted(_graphs(self._group)))

    def provenance(self):
        return {'source_schema': SCHEMA, 'archive_sha256': self.archive_sha256,
                'analysis_revision': self._manifest['analysis_revision'], 'snapshot_id': self._manifest['snapshot_id'],
                'repository_id': self._manifest['repository_id'], 'selection_id': self._manifest['selection_id'],
                'producer_status': json.loads(json.dumps(self._manifest['status'])), 'complete': self._manifest['complete'],
                'archive_integrity_verified': True, 'source_freshness_rechecked': False,
                'producer_authenticity_verified': False, 'observation_independence_established': False}

    def records(self, table):
        """Iterate independent copies of the validated typed records."""
        _require({**FORMATS, **OPTIONAL_FORMATS}.get(table) == 'jsonl', 'unknown typed record table')
        for row in _expected_lines(self._group, table):
            yield json.loads(json.dumps(row, ensure_ascii=True, allow_nan=False))

    def metric_frame(self, table='file_metrics.csv'):
        """Use nullable integer columns; identifiers and status are never numeric predictors."""
        import pandas as pd
        _require(table in self._tables, 'unknown metric table')
        columns = FILE_COLUMNS if table == 'file_metrics.csv' else GRAPH_COLUMNS
        metadata = columns[:3] if table == 'file_metrics.csv' else columns[:1]
        frame = pd.read_csv(io.BytesIO(self._tables[table]), dtype={c: 'string' if c in metadata else 'Int64' for c in columns},
                            keep_default_na=False, na_values={c: [''] for c in columns if c not in metadata})
        frame.attrs['provenance'] = self.provenance()
        frame.attrs['non_predictor_columns'] = metadata
        return frame

    def export_to(self, output, *, lenses=None):
        """Create a new local directory, retaining the verified archive and provenance.

        Fixed output names only. Refuse existing directories; on a write error,
        remove only files created by this invocation. No source path is opened.
        """
        selected = list(self.lenses if lenses is None else lenses)
        _require(len(set(selected)) == len(selected) and all(l in self.lenses for l in selected),
                 'duplicate or unavailable graph lens')
        projections, unavailable = {}, []
        for lens in selected:
            if not _graphs(self._group)[lens]['graph_view']['nodes']:
                unavailable.append(lens)
            else:
                projections[lens] = self.graph(lens)
        root = Path(output)
        root.mkdir(mode=0o700, parents=False, exist_ok=False)
        created = []
        entries = []
        def write(name, raw):
            target = root / name
            with target.open('xb') as stream:
                created.append(target)
                stream.write(raw)
            target.chmod(0o600)
            entries.append({'path': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        try:
            write('source-export.zip', self._raw)
            for name, raw in self._tables.items():
                write(name, raw)
            for lens, obj in projections.items():
                write(lens + '.structured.json', obj.to_json().encode('utf-8'))
            receipt = {'schema': 'ml-lab.analysis-export-import@1', 'provenance': self.provenance(),
                       'source_archive': 'source-export.zip', 'files': entries.copy(),
                       'graphs': {lens: lens + '.structured.json' for lens in projections},
                       'empty_graph_lenses': unavailable,
                       'unselected_graph_lenses': sorted(set(self.lenses) - set(selected)),
                       'tables': {'file_metrics.csv': {'observation_unit': 'source', 'non_predictor_columns': FILE_COLUMNS[:3]},
                                  'graph_metrics.csv': {'observation_unit': 'graph', 'non_predictor_columns': GRAPH_COLUMNS[:1]}},
                       'missing_metric_encoding': '', 'source_text_retained': True,
                       'notes': ['All original evidence remains in source-export.zip.',
                                 'Blank metrics are missing, not zero. No observations were inferred from graph nodes.']}
            write('import_receipt.json', (json.dumps(receipt, indent=2, ensure_ascii=True) + '\n').encode('utf-8'))
            return receipt
        except BaseException:
            for path in reversed(created):
                path.unlink()
            root.rmdir()
            raise

    def graph(self, lens):
        _require(lens in self.lenses, 'requested graph lens unavailable')
        entry = _graphs(self._group)[lens]
        view = entry['graph_view']
        _require(bool(view['nodes']), 'empty graph cannot become a StructuredObject')
        mapping = {e['id']: e for e in entry['evidence']}
        nodes = [{'id': n['id'], 'kind': n['kind'], 'label': n.get('label'),
                  'attributes': {'original_record': n, 'evidence': mapping[n['id']]}} for n in view['nodes']]
        edges = [{'id': e['id'], 'kind': e['kind'], 'source_id': e['source'], 'target_id': e['target'],
                  'directed': e['directed'], 'attributes': {'original_record': e, 'evidence': mapping[e['id']]}}
                 for e in view['edges']]
        kind = 'directed_graph'
        if lens == 'ast_graph_view':
            roots = set(n['id'] for n in nodes) - {e['target_id'] for e in edges}
            kind = 'tree' if len(roots) == 1 else 'forest'
        return StructuredObject.from_dict({'schema': CONTRACT_SCHEMA, 'topology': {'kind': kind},
            'nodes': nodes, 'edges': edges, 'observation_unit': 'graph', 'observations': [],
            'provenance': {**self.provenance(), 'adapter': SCHEMA, 'lens': lens,
                           'source_graph_metadata': {k: v for k, v in view.items() if k not in ('nodes','edges')},
                           'semantics': 'retained provider evidence; no runtime or probabilistic claims'}})


class AnalysisExportGraphAdapter:
    """Explicit lens of a validated export; other lenses remain in the original ZIP."""
    def __init__(self, lens):
        self.lens = lens

    def adapt(self, source):
        _require(isinstance(source, AnalysisExport), 'load and verify the structured export before adapting')
        return AdaptationResult(source.graph(self.lens), SCHEMA,
            warnings=('Selected graph only; original package retains all other evidence.',
                      'Graph records do not establish aligned observations or verified runtime relationships.'))
