"""IAW-09: immutable, explicit HIA result publications (not observation inputs)."""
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
                        _json_document, _collection, _SCAN_ROOTS)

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
    if source['primary_path'].split('/', 1)[0] not in _SCAN_ROOTS or not source['primary_path'].endswith(('.csv.collection.json', '.tsv.collection.json')):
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
    _validate(doc)
    expected = Path(primary_path).name.split('.')[0]
    source = doc['source']
    descriptor = InternalArtifactDescriptor('analysis_result', SCHEMA, primary_path,
        (ArtifactFile('report', primary_path, expected, size),), 'result_only',
        'descriptive', None, (source['artifact_id'],))
    problems = []
    status = 'verified' if actual == expected else 'changed'
    if status == 'changed':
        problems.append('Analysis publication bytes differ from content-addressed filename')
    lineage = 'unavailable'
    try:
        parent = _collection(root, source['primary_path'])
        lineage = ('publication_matches' if parent.verification.status == 'verified' and
                   parent.descriptor.artifact_id == source['artifact_id'] else 'publication_changed_or_unverified')
    except (ValueError, OSError, TypeError, KeyError):
        pass
    if lineage != 'publication_matches':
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
    software = {'ml_lab': __version__}
    for package in ('numpy', 'scipy', 'scikit-learn'):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    doc = {'schema': SCHEMA, 'source': {'artifact_id': original['artifact_id'],
        'primary_path': metadata['path'], 'revision': 'sha256:' + metadata['sha256'],
        'source_digest': source_sha256(source), 'binding_digest': original['binding_digest']},
        'configuration': configuration, 'report': report, 'software': software}
    _validate(doc)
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
