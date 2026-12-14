"""Immutable, explicit HIA and observed-information result publications."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from importlib.metadata import version, PackageNotFoundError

from ml_lab import __version__
from .contracts import ArtifactFile, ArtifactVerification, InternalArtifactDescriptor, _relative_path
from .discovery import (DiscoveredArtifact, ArtifactDiscoveryError, _root, _project_file,
                        _json_document, _collection)

NETWORK_PUBLICATION_SCHEMA = "ml-lab.information-analysis-publication@1"
SCHEMA = 'ml-lab.hia-analysis-publication@1'
DIRECTORY = 'artifacts/hia_analysis'
REPORT_SCHEMAS = frozenset('ml-lab.' + name + '@1' for name in (
    'hia-atomic-statistics', 'hia-neighbor-relationships', 'hia-branch-statistics',
    'hia-level-statistics', 'hia-conditional-level-information',
    'hia-conditional-independence-model', 'hia-network-information-accounting'))


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def _fingerprint(value, prefix='sha256:'):
    return isinstance(value, str) and re.fullmatch(re.escape(prefix) + r'[0-9a-f]{64}', value) is not None


def _validate(doc):
    if set(doc) != {'schema', 'source', 'configuration', 'report', 'software'} or doc['schema'] != SCHEMA:
        raise ArtifactDiscoveryError('invalid HIA publication schema')
    source, config, report, software = (doc[k] for k in ('source', 'configuration', 'report', 'software'))
    if not all(isinstance(x, dict) for x in (source, config, report, software)):
        raise ArtifactDiscoveryError('invalid HIA publication fields')
    if set(source) != {'artifact_id', 'primary_path', 'revision', 'source_digest', 'binding_digest'}:
        raise ArtifactDiscoveryError('invalid HIA source lineage fields')
    _relative_path(source['primary_path'])
    if not source['primary_path'].endswith(('.csv.collection.json', '.tsv.collection.json')):
        raise ArtifactDiscoveryError('HIA publication requires XML collection lineage')
    if not _fingerprint(source['artifact_id'], 'internal:sha256:') or not all(
            _fingerprint(source[k]) for k in ('revision', 'source_digest', 'binding_digest')):
        raise ArtifactDiscoveryError('invalid HIA lineage fingerprint')
    if (not isinstance(report.get('schema'), str) or report['schema'] not in REPORT_SCHEMAS or
            report.get('source_digest') != source['source_digest'] or
            not _fingerprint(report.get('binding_digest')) or
            config.get('source_revision') != source['revision']):
        raise ArtifactDiscoveryError('HIA report and configuration do not match source lineage')
    if not isinstance(software.get('ml_lab'), str):
        raise ArtifactDiscoveryError('missing producer version')


def inspect_analysis_publication(project_root, primary_path):
    root = _root(project_root)
    if not re.fullmatch(DIRECTORY + r'/[0-9a-f]{64}\.analysis\.json', primary_path):
        raise ArtifactDiscoveryError('unsupported HIA publication path')
    doc, size, actual = _json_document(root, primary_path)
    network = doc.get('schema') == NETWORK_PUBLICATION_SCHEMA
    try:
        (_validate_network if network else _validate)(doc)
    except (KeyError, AttributeError, TypeError, RecursionError) as exc:
        raise ArtifactDiscoveryError('invalid analysis publication fields') from exc
    expected = Path(primary_path).name.split('.')[0]
    source = doc['source']
    descriptor = InternalArtifactDescriptor('analysis_result', doc['schema'], primary_path,
        (ArtifactFile('report', primary_path, expected, size),), 'result_only',
        'descriptive', None, (source['artifact_id'],) if source['artifact_id'] else ())
    problems = []
    status = 'verified' if actual == expected else 'changed'
    if status == 'changed':
        problems.append('Analysis publication bytes differ from content-addressed filename')
    lineage = 'unavailable'
    try:
        if status != 'verified':
            pass  # Never resolve source references from changed report bytes.
        elif network:
            lineage = _network_lineage(root, source)
        else:
            parent = _collection(root, source['primary_path'])
            lineage = ('publication_matches' if parent.verification.status == 'verified' and
                   parent.descriptor.artifact_id == source['artifact_id'] else 'publication_changed_or_unverified')
    except (ValueError, OSError, TypeError, KeyError, RecursionError):
        pass
    if lineage not in ('publication_matches', 'source_revision_matches'):
        problems.append('Recorded source lineage: ' + lineage)
    # Parent publication identity is not a replay of the historical estimator or bridge.
    item = DiscoveredArtifact(descriptor, ArtifactVerification(descriptor.artifact_id, status,
        (primary_path,) if status == 'verified' else (), problems=tuple(problems)), 'hia_analysis_publication')
    return item, doc, lineage


def publish_analysis(project_root, *, source, metadata, configuration, report):
    """Called only after a server-side estimator; never accepts an uploaded report route."""
    from ml_lab.structured import source_sha256
    from ml_lab.ui.internal_artifact_selection import INTERNAL_XML_KIND
    from ml_lab.ui.relational_source import INTERNAL_KIND
    from ml_lab.ui.structured_workbench import read_source
    root = _root(project_root)
    if metadata.get('kind') != INTERNAL_XML_KIND and not str(metadata.get('kind','')).startswith(INTERNAL_KIND):
        raise ArtifactDiscoveryError('publication requires a verified internal XML selection')
    original = metadata['internal_publication']
    # Revalidate the current publication after estimation, before any write.
    fresh_source, fresh = read_source(root, metadata['path'], metadata['kind'], metadata['sha256'])
    if fresh['internal_publication']['artifact_id'] != original['artifact_id']:
        raise ArtifactDiscoveryError('source publication changed during analysis')
    if (source_sha256(fresh_source) != source_sha256(source) or
            fresh['internal_publication']['binding_digest'] != original['binding_digest']):
        raise ArtifactDiscoveryError('source binding changed during analysis')
    software = _software_versions()
    doc = {'schema': SCHEMA, 'source': {'artifact_id': original['artifact_id'],
        'primary_path': metadata['path'], 'revision': 'sha256:' + metadata['sha256'],
        'source_digest': source_sha256(source), 'binding_digest': original['binding_digest']},
        'configuration': configuration, 'report': report, 'software': software}
    _validate(doc)
    return _write_publication(root, doc)


def _software_versions():
    software = {'ml_lab': __version__}
    for package in ('numpy', 'scipy', 'scikit-learn'):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    return software


def _write_publication(root, doc):
    raw = _json_bytes(doc)
    relative = DIRECTORY + '/' + hashlib.sha256(raw).hexdigest() + '.analysis.json'
    path = _project_file(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _project_file(root, relative)
    # Atomic no-overwrite publication: an identical rerun is idempotent.
    fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(temporary)
    item, _, _ = inspect_analysis_publication(root, relative)
    if item.verification.status != 'verified':
        raise ArtifactDiscoveryError('existing analysis publication is not verified; no overwrite performed')
    return item.to_dict()



def _network_source(source, metadata):
    from ml_lab.structured import source_sha256
    publication = metadata.get('internal_publication') or {}
    return {'artifact_id': publication.get('artifact_id'),
            'primary_path': metadata['path'], 'kind': metadata['kind'],
            'population_id': metadata.get('population_id'),
            'revision': 'sha256:' + metadata['sha256'],
            'source_digest': source_sha256(source),
            'binding_digest': publication.get('binding_digest')}


def _network_lineage(root, recorded):
    from ml_lab.ui.structured_workbench import read_source
    # Reopening never runs an estimator. The historical result is distinct
    # from the current source, and can still be inspected if it has changed.
    source, metadata = read_source(root, recorded['primary_path'], recorded['kind'],
                                   recorded['revision'][7:])
    return ('source_revision_matches' if _network_source(source, metadata) == recorded
            else 'source_changed_or_unverified')


def _validate_network(doc):
    from ml_lab.structured.network_information import SCHEMA as REPORT_SCHEMA
    if set(doc) != {'schema', 'source', 'configuration', 'report', 'software'} or doc['schema'] != NETWORK_PUBLICATION_SCHEMA:
        raise ArtifactDiscoveryError('invalid information publication schema')
    source, config, report, software = (doc[k] for k in ('source', 'configuration', 'report', 'software'))
    if not all(isinstance(x, dict) for x in (source, config, report, software)):
        raise ArtifactDiscoveryError('invalid information publication fields')
    if set(source) != {'artifact_id', 'primary_path', 'kind', 'population_id', 'revision', 'source_digest', 'binding_digest'}:
        raise ArtifactDiscoveryError('invalid information source lineage fields')
    _relative_path(source['primary_path'])
    if (not isinstance(source['kind'], str) or not source['kind'] or
            (source['population_id'] is not None and not isinstance(source['population_id'], str)) or
            not all(_fingerprint(source[k]) for k in ('revision', 'source_digest')) or
            (source['artifact_id'] is not None and not _fingerprint(source['artifact_id'], 'internal:sha256:')) or
            (source['binding_digest'] is not None and (source['artifact_id'] is None or
             not _fingerprint(source['binding_digest'])))):
        raise ArtifactDiscoveryError('invalid information source fingerprint')
    if (report.get('schema') != REPORT_SCHEMA or report.get('source_digest') != source['source_digest'] or
            config.get('source_revision') != source['revision'] or
            not isinstance(software.get('ml_lab'), str)):
        raise ArtifactDiscoveryError('information report does not match source lineage')
    if set(config) != {'source_revision', 'variables', 'conditioning', 'bins', 'missing_policy', 'min_samples', 'min_stratum_samples'}:
        raise ArtifactDiscoveryError('invalid information estimator configuration')
    estimator = report.get('estimator', {})
    if (config['variables'] != report.get('variables') or config['conditioning'] != report.get('conditioning') or
            any(config[k] != estimator.get(k) for k in ('missing_policy', 'min_samples', 'min_stratum_samples'))):
        raise ArtifactDiscoveryError('information report differs from estimator configuration')
    # Result-only contract: every attempted pair is present, including failures.
    from itertools import combinations
    from ml_lab.ui.structured_network_view import association_view
    nodes, pairs = report.get('nodes'), report.get('pairs')
    if not isinstance(nodes, list) or not isinstance(pairs, list):
        raise ArtifactDiscoveryError('invalid information matrix records')
    ids = [node['id'] for node in nodes]
    if (len(ids) != len(set(ids)) or [node['variable_id'] for node in nodes] != config['variables'] or
            [(pair['source_id'], pair['target_id']) for pair in pairs] != list(combinations(ids, 2)) or
            len({pair['id'] for pair in pairs}) != len(pairs)):
        raise ArtifactDiscoveryError('incomplete or inconsistent information matrix records')
    association_view(report, source_revision=source['revision'])


def publish_information_analysis(project_root, *, source, metadata, configuration, report):
    """Publish only an estimator result computed by the owner, never a client report."""
    root = _root(project_root)
    recorded = _network_source(source, metadata)
    if _network_lineage(root, recorded) != 'source_revision_matches':
        raise ArtifactDiscoveryError('source binding changed during analysis')
    doc = {'schema': NETWORK_PUBLICATION_SCHEMA, 'source': recorded,
           'configuration': configuration, 'report': report, 'software': _software_versions()}
    _validate_network(doc)
    return _write_publication(root, doc)
