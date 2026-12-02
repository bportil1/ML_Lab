"""IAW-11 read-only lifecycle diagnostics. No recovery writes or migration.

A previously verified descriptor is a reference, not new authority. Every
candidate is checked by the current native verifier and compared member by
member. A move never silently changes an existing analysis source selection.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .contracts import InternalArtifactDescriptor
from .discovery import (ArtifactDiscoveryError, discover_internal_artifacts,
                        _root, _project_file, _file_digest)

SCHEMA = 'ml-lab.internal-artifact-lifecycle@1'


def _layout(descriptor: InternalArtifactDescriptor):
    parent = Path(descriptor.primary_path).parent
    # Preserve role, relative layout, bytes and checksum, not just primary ID.
    return sorted((m.role, str(Path(m.path).relative_to(parent)), m.sha256, m.size_bytes)
                  for m in descriptor.files)


def inspect_artifact_lifecycle(project_root: str | Path, *,
                               previous: InternalArtifactDescriptor | None = None) -> dict[str, Any]:
    """Rebuild inventory and diagnose recovery candidates; never mutate files.

    ``previous`` is an explicit reference captured before a move or failure.
    Verified matches are candidates, not authorization to rewrite references.
    All duplicate locations (including unhealthy ones) remain visible.
    """
    if previous is not None and not isinstance(previous, InternalArtifactDescriptor):
        raise ArtifactDiscoveryError('previous must be a validated artifact descriptor')
    root = _root(project_root)
    report = discover_internal_artifacts(root)
    groups = defaultdict(list)
    for item in report.artifacts:
        groups[item.descriptor.artifact_id].append(item)
    duplicates = [{'artifact_id': key, 'locations': [
        {'primary_path': x.descriptor.primary_path, 'status': x.verification.status,
         'authority': x.authority} for x in items]}
        for key, items in sorted(groups.items()) if len(items) > 1]
    result = {'schema': SCHEMA, 'inventory': report.to_dict(), 'duplicates': duplicates,
              'recovery': None, 'writes_performed': False,
              'migration_performed': False}
    if previous is None:
        return result
    locations = []
    for item in groups.get(previous.artifact_id, []):
        d = item.descriptor
        try:
            same_layout = _layout(d) == _layout(previous)
        except ValueError:
            same_layout = False  # non-bundle layouts require a producer-specific migration
        eligible = same_layout and item.verification.status == 'verified'
        locations.append({'primary_path': d.primary_path, 'status': item.verification.status,
                          'member_identity_matches': same_layout, 'eligible': eligible,
                          'authoritative_lineage_verified': item.verification.authoritative_lineage_verified})
    eligible = [x for x in locations if x['eligible']]
    if len(locations) > 1:
        state = 'ambiguous'
    elif len(eligible) == 1:
        state = 'unchanged' if eligible[0]['primary_path'] == previous.primary_path else 'relocation_candidate'
    elif locations:
        state = 'unverified'
    else:
        state = 'missing_or_changed'
    # Distinguish original missing bytes from damaged bytes even if the native
    # verifier cannot produce a descriptor (e.g. a broken/unknown manifest).
    original = []
    for member in previous.files:
        try:
            path = _project_file(root, member.path)
            size, digest = _file_digest(path)
            status = 'matching' if (size, digest) == (member.size_bytes, member.sha256) else 'changed'
        except FileNotFoundError:
            status = 'missing'
        except (OSError, ValueError):
            status = 'unreadable_or_unsafe'
        original.append({'path': member.path, 'status': status})
    result['recovery'] = {'artifact_id': previous.artifact_id, 'previous_path': previous.primary_path,
                          'status': state, 'locations': locations, 'original_members': original,
                          'automatic_relink': False}
    return result
