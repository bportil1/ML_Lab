"""HDM-11: owner-verified XML collection streaming to a private SQLite index.

Only an explicit, already authorized manifest path may be passed here. Disk
spooling is temporary, local, and scoped by the exact manifest path. No remote
reads, user-provided SQL, filesystem discovery or automatic publication occurs.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import atexit
import hashlib
import json
from pathlib import Path
import tempfile
import threading

from .xml_null_export import (COMMENTS, encoding_manifest, iter_null_aware_collection_rows,
                              verify_null_aware_collection_table)
from .xml_population_matrix import verify_population_manifest, population_declaration
from .xml_relational_export import RECORD_ID, PARENT_ID, OUTPUT_ID, SCHEMA as RELATION_SCHEMA

# Cache only fully validated, immutable read indexes; metadata stamps guard
# subsequent requests, and direct extraction/publication rechecks SHA-256.
# LRU is a storage-resource policy, never a dataset/record count ceiling.
_INDEX_LOCK = threading.RLock()
_INDEX_CACHE = OrderedDict()
_INDEX_CACHE_SIZE = 3


def _fingerprint(path: Path):
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError('Collection member must be a regular, authorized local file')
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _digest(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _members(manifest_path: Path, manifest: dict):
    members = [manifest['main_dataset'], *manifest['child_datasets']]
    for member in members:
        path = Path(member['path'])
        if path.parent != manifest_path.parent or path.is_symlink() or path.resolve() != path:
            raise ValueError('Collection members must be regular sibling files')
        yield path, member


def _prepare(manifest_path: Path):
    _fingerprint(manifest_path)
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get('schema') != 'ml-lab.xml-collection-materialization@1':
        raise ValueError('Unrecognized XML collection manifest')
    event_path, event_raw = verify_population_manifest(manifest_path, manifest)
    if manifest.get('relationships', {}).get('schema') != RELATION_SCHEMA or not manifest['relationships'].get(
            'parent_links_target_original_occurrences') is True:
        raise ValueError('Unverified XML occurrence relationships')
    declarations = [manifest['relationships']['main'], *manifest['relationships']['children']]
    named = ['main', *(m['name'] for m in manifest['child_datasets'])]
    if len(named) != len(set(named)) or [d['name'] for d in declarations] != named:
        raise ValueError('Population declaration order or identity is invalid')
    source = {'owner': 'ml_lab.xml_collection',
              'artifact_id': 'xml-collection:' + hashlib.sha256(str(manifest_path).encode()).hexdigest(),
              'revision': hashlib.sha256(raw).hexdigest()}
    definitions = []
    sources = {s['relative_path'] for s in manifest['sources']}
    if not sources:
        raise ValueError('Collection has no source occurrences')
    for (table_path, member), declaration in zip(_members(manifest_path, manifest), declarations):
        name = declaration['name']
        confirmed = population_declaration(manifest, member)
        if confirmed != declaration or declaration.get('record_key') != RECORD_ID:
            raise ValueError('Unverified XML population link declaration')
        definitions.append({'name': name, 'parent_table': declaration.get('parent_table') if name != 'main' else None,
                            'structural_path': declaration['structural_path'],
                            'allow_repeat_rows': bool(declaration.get('record_key_may_repeat_in_output')) if name == 'main' else False})
    return manifest, definitions, sources, event_path, event_raw, source


def _iter_rows(manifest_path, manifest, sources):
    allowed = set(encoding_manifest()['reason_codes'])
    seen_members = set()
    for name, (table_path, member) in zip(
            ['main', *(m['name'] for m in manifest['child_datasets'])], _members(manifest_path, manifest)):
        # Verification is streaming (SHA-256), and is repeated after decoding.
        if verify_null_aware_collection_table(table_path, manifest=manifest_path) != member:
            raise ValueError('Collection table differs from its declared artifact')
        if table_path in seen_members:
            raise ValueError('Duplicate collection table path')
        seen_members.add(table_path)
        count = 0
        for row in iter_null_aware_collection_rows(table_path, manifest=manifest_path):
            count += 1
            reasons_raw = row.get(COMMENTS)
            try:
                reasons = json.loads(reasons_raw) if reasons_raw else {}
            except (ValueError, TypeError) as exc:
                raise ValueError('Invalid XML Comments null provenance JSON') from exc
            metadata = {RECORD_ID, PARENT_ID, OUTPUT_ID, '__source_file'}
            cells = {key: value for key, value in row.items() if key not in metadata}
            if (not isinstance(reasons, dict) or any(not isinstance(k, str) or v not in allowed
                    or k not in cells or cells[k] is not None for k, v in reasons.items())):
                raise ValueError('Invalid XML per-field null provenance')
            source_file = row.get('__source_file')
            if source_file not in sources:
                raise ValueError('Unrecognized XML source identity')
            yield {'population': name, 'record_id': row.get(RECORD_ID),
                   'parent_record_id': row.get(PARENT_ID) if name != 'main' else None,
                   'source_file': source_file,
                   'output_id': row.get(OUTPUT_ID) if name == 'main' else row.get(RECORD_ID),
                   'cells': cells, 'null_reasons': reasons}
        if count != member['row_count'] or verify_null_aware_collection_table(
                table_path, manifest=manifest_path) != member:
            raise ValueError('Collection table changed while indexing')


class _Entry:
    def __init__(self, index, tmp, stamps):
        self.index, self.tmp, self.stamps = index, tmp, stamps

    def close(self):
        self.index.close()
        self.tmp.cleanup()


def _close_all():
    with _INDEX_LOCK:
        while _INDEX_CACHE:
            _INDEX_CACHE.popitem(last=False)[1].close()

atexit.register(_close_all)


def _verified_stamps(manifest_path: Path, *, sha: bool):
    _fingerprint(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    verify_population_manifest(manifest_path, manifest)
    members = list(_members(manifest_path, manifest))
    from .xml_collection_provenance import provenance_path
    event_path = provenance_path(Path(manifest['main_dataset']['path']))
    stamp = [(str(manifest_path), _fingerprint(manifest_path)),
             (str(event_path), _fingerprint(event_path))]
    for path, member in members:
        stamp.append((str(path), _fingerprint(path)))
        if sha and _digest(path) != member['sha256']:
            raise ValueError('Collection table checksum changed after indexing')
    return tuple(stamp)


@contextmanager
def indexed_xml_linked_datamatrix(manifest_path: str | Path, *, strict_hash: bool = False):
    """Yield a revision-scoped index, with lifecycle and synchronization owned here.

    Metadata stamp checks suffice for ordinary paging *after* a full verified
    build. Strict SHA-256 rechecks are required for exports and publication.
    The lock prevents index eviction during an active caller's operation.
    """
    from pah_shared import DiskLinkedDataMatrix
    path = Path(manifest_path).absolute()
    with _INDEX_LOCK:
        current_stamp = _verified_stamps(path, sha=strict_hash)
        key = str(path)
        cached = _INDEX_CACHE.get(key)
        if cached and cached.stamps != current_stamp:
            _INDEX_CACHE.pop(key).close()
            cached = None
        if cached is None:
            manifest, definitions, sources, event_path, event_raw, source = _prepare(path)
            tmp = tempfile.TemporaryDirectory(prefix='ml_lab_hdm11_')
            try:
                index = DiskLinkedDataMatrix(
                    database_path=Path(tmp.name)/'occurrences.sqlite', source=source,
                    populations=definitions, occurrences=_iter_rows(path, manifest, sources))
                if hashlib.sha256(path.read_bytes()).hexdigest() != source['revision']:
                    raise ValueError('XML manifest changed during hierarchy indexing')
                if event_path.read_bytes() != event_raw:
                    raise ValueError('XML provenance event changed during indexing')
                if _verified_stamps(path, sha=True) != current_stamp:
                    raise ValueError('XML source files changed during hierarchy indexing')
            except BaseException:
                if 'index' in locals():
                    index.close()
                tmp.cleanup()
                raise
            cached = _Entry(index, tmp, current_stamp)
            _INDEX_CACHE[key] = cached
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > _INDEX_CACHE_SIZE:
            _INDEX_CACHE.popitem(last=False)[1].close()
        yield cached.index


def indexed_xml_population_inventory(manifest_path: str | Path):
    """HDM-11 page inventory using verified disk-indexed XML populations.

    Legacy/unlinked collections retain their preexisting inventory path.
    """
    path = Path(manifest_path).absolute()
    manifest = json.loads(path.read_bytes())
    links = manifest.get('relationships')
    if not isinstance(links, dict) or links.get('schema') != RELATION_SCHEMA or not links.get(
            'parent_links_target_original_occurrences'):
        from .xml_population_matrix import collection_population_inventory
        return collection_population_inventory(path)
    with indexed_xml_linked_datamatrix(path) as index:
        count = index.population_row_counts()
        members = {'main': manifest['main_dataset']}
        members.update({m['name']: m for m in manifest['child_datasets']})
        return {'manifest_path': str(path), 'manifest_sha256': index.source['revision'],
                'populations': [{'name': name, 'path': member['path'], 'row_count': count[name],
                                 'parent_table': pop['parent_table'],
                                 'structural_path': pop['structural_path'],
                                 'relationship_status': 'verified_links'}
                                for name,pop in index.populations.items()
                                for member in [members[name]]]}
