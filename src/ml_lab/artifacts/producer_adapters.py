"""IAW-10: built-in, typed, read-only producer adapters.

Only known producer locations and schemas are supported. No plugin execution,
external file intake, new registry, or inferred observation binding.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .contracts import ArtifactFile, ArtifactVerification, InternalArtifactDescriptor
from .discovery import (
    ArtifactDiscoveryError, ArtifactUnsupportedError, DiscoveredArtifact,
    _collection, _typed, _json_document, _member, _project_file, _status, _table_check,
)


def _local_ref(root: Path, claimed: str) -> str:
    """Only canonical local references; never resolve an external path or symlink."""
    if not isinstance(claimed, str):
        raise ArtifactDiscoveryError('invalid producer path reference')
    path = Path(claimed)
    try:
        relative = path.relative_to(root).as_posix() if path.is_absolute() else claimed
    except ValueError as exc:
        raise ArtifactDiscoveryError('producer reference outside current project; relocation needs explicit verification') from exc
    _project_file(root, relative)
    return relative


def _result(kind, schema, relative, members, problems, authority, *, observation='unknown', notes=()):
    descriptor = InternalArtifactDescriptor(kind, schema, relative, tuple(members),
                                             observation, 'descriptive')
    status = _status(problems)
    return DiscoveredArtifact(descriptor, ArtifactVerification(
        descriptor.artifact_id, status,
        tuple(m.path for m in members) if status == 'verified' else (),
        problems=tuple(detail for _, detail in problems) + tuple(notes)), authority)


def inspect_derived(root: Path, relative: str) -> DiscoveredArtifact:
    """Verify native transform manifest, adjacent dataset, recipe and event.

    Historical source availability is separate from output integrity. Native
    event IDs are consistency checks, not signatures or proof of execution.
    """
    from ml_lab.data.provenance import _json_sha256
    doc, size, digest = _json_document(root, relative)
    schema = 'ml-lab.derived-dataset@1'
    if doc.get('schema') != schema:
        raise ArtifactUnsupportedError('unsupported derived dataset manifest')
    dataset = relative.removesuffix('.manifest.json')
    derived, source, provenance = (doc.get(k) for k in ('derived', 'source', 'provenance'))
    if not all(isinstance(v, dict) for v in (derived, source, provenance)):
        raise ArtifactDiscoveryError('derived manifest lacks native producer evidence')
    recipe_path = dataset + '.recipe.json'
    event_path = dataset + '.provenance.json'
    if (_local_ref(root, derived.get('path')) != dataset or
            _local_ref(root, doc.get('recipe_path')) != recipe_path or
            _local_ref(root, provenance.get('path')) != event_path):
        raise ArtifactDiscoveryError('derived producer paths do not match adjacent members')
    problems = []
    members = [ArtifactFile('manifest', relative, digest, size),
               _member(root, 'dataset', dataset, derived.get('sha256'), problems)]
    recipe, n, sha = _json_document(root, recipe_path)
    members.append(ArtifactFile('mapping', recipe_path, sha, n))
    event, n, sha = _json_document(root, event_path)
    members.append(ArtifactFile('provenance', event_path, sha, n))
    event_recipe = event.get('recipe')
    if not isinstance(event_recipe, dict):
        raise ArtifactDiscoveryError('transformation event lacks recipe')
    transformation_id = 'transformation:sha256:' + _json_sha256({
        'source_dataset_id': source.get('dataset_id'), 'derived_dataset_id': derived.get('dataset_id'),
        'recipe_sha256': _json_sha256(recipe)})
    event_id = 'event:sha256:' + _json_sha256({
        'transformation_id': transformation_id, 'created_at': doc.get('created_at'),
        'source_path': source.get('path'), 'derived_path': derived.get('path')})
    if (event.get('schema') != 'ml-lab.transformation-event@1' or
            event.get('authoritative') is not True or event.get('relation') != 'derived_from' or
            event.get('source') != source or event.get('derived') != derived or
            event.get('transformation_id') != transformation_id or
            event.get('event_id') != event_id or provenance.get('event_id') != event_id or
            event.get('created_at') != doc.get('created_at') or
            _local_ref(root, event.get('manifest_path')) != relative or
            _local_ref(root, event_recipe.get('path')) != recipe_path or
            event_recipe.get('snapshot') != recipe or doc.get('recipe') != recipe or
            event_recipe.get('sha256') != _json_sha256(recipe) or
            event.get('operations') != doc.get('operations')):
        problems.append(('changed', 'native transformation event, manifest and recipe disagree'))
    _table_check(root, dataset, {'columns': derived.get('column_names'),
                                'row_count': derived.get('rows')}, problems)
    notes = ['Native transformation lineage recorded; source replay and independence not established.']
    return _result('derived_dataset', schema, relative, members, problems, 'transformation_manifest',
                   observation='unknown', notes=notes)


def inspect_profile(root: Path, relative: str) -> DiscoveredArtifact:
    doc, size, digest = _json_document(root, relative)
    schema = 'ml-lab.data-profile-run@1'
    if doc.get('schema') != schema:
        raise ArtifactUnsupportedError('unsupported profile run manifest')
    if not isinstance(doc.get('profiles'), list):
        raise ArtifactDiscoveryError('invalid profile inventory')
    problems = []
    members = [ArtifactFile('manifest', relative, digest, size)]
    directory = Path(relative).parent
    collection = (directory / 'profile_collection.json').as_posix()
    if _local_ref(root, doc.get('collection_path')) != collection:
        raise ArtifactDiscoveryError('invalid profile collection reference')
    claims = [(collection, doc.get('collection_sha256'))]
    for index, entry in enumerate(doc['profiles']):
        if not isinstance(entry, dict) or entry.get('index') != index:
            raise ArtifactDiscoveryError('invalid profile entry index')
        path = _local_ref(root, entry.get('profile_path'))
        if Path(path).parent != directory / 'profiles' or not path.endswith('.json'):
            raise ArtifactDiscoveryError('profile member outside native run directory')
        claims.append((path, entry.get('profile_sha256')))
    if len({p for p, _ in claims}) != len(claims):
        raise ArtifactDiscoveryError('duplicate profile members')
    for path, sha in claims:
        if sha is None:
            # Legacy profile manifests have no output hashes. Never fabricate them.
            problems.append(('incomplete', 'legacy profile member lacks recorded checksum: ' + path))
        else:
            members.append(_member(root, 'report', path, sha, problems))
    return _result('analysis_result', schema, relative, members, problems, 'profile_run_manifest',
                   observation='result_only', notes=('Profile results are not observation datasets.',))


@dataclass(frozen=True)
class ProducerAdapter:
    name: str
    matches: Callable[[str], bool]
    inspect: Callable[[Path, str], DiscoveredArtifact]


def _hia(root, relative):
    from .analysis_publication import inspect_analysis_publication
    return inspect_analysis_publication(root, relative)[0]


def _structured_test(root, relative):
    from .structured_test_checkpoints import inspect_test_checkpoint
    return inspect_test_checkpoint(root, relative)[0]


def _under(relative, directory):
    return Path(relative).parts[:2] == tuple(directory.split('/'))


# Native, static allowlist. Experiment registry remains a separate native index
# adapter, including representation/comparison outputs where registered.
PRODUCER_ADAPTERS = (
    ProducerAdapter('xml_collection', lambda p: p.endswith(('.csv.collection.json', '.tsv.collection.json')), _collection),
    ProducerAdapter('typed_xml_preview', lambda p: _under(p, 'artifacts/xml_typed_previews') and p.endswith('.json'), lambda r, p: _typed(r, p, preview=True)),
    ProducerAdapter('typed_xml_records', lambda p: _under(p, 'artifacts/xml_typed_records') and p.endswith('.json'), lambda r, p: _typed(r, p, preview=False)),
    ProducerAdapter('structured_test_network', lambda p: _under(p, 'artifacts/structured_test_network') and p.endswith('.stn.json'), _structured_test),
    ProducerAdapter('hia_analysis', lambda p: _under(p, 'artifacts/hia_analysis') and p.endswith('.analysis.json'), _hia),
    ProducerAdapter('derived_dataset', lambda p: p.endswith(('.csv.manifest.json', '.tsv.manifest.json')), inspect_derived),
    ProducerAdapter('profile_run', lambda p: Path(p).parts[:3] == ('analysis', 'data', 'profile_runs') and len(Path(p).parts) == 5 and Path(p).name == 'manifest.json', inspect_profile),
)


def adapter_for(relative: str):
    matches = [adapter for adapter in PRODUCER_ADAPTERS if adapter.matches(relative)]
    if len(matches) > 1:
        raise ArtifactDiscoveryError('ambiguous native producer adapter')
    return matches[0] if matches else None
