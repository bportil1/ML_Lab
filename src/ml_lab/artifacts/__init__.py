"""Domain-neutral, project-local internal artifact contracts (IAW-01).

This package does not scan, write, register, or migrate project artifacts.
"""
from .contracts import (
    ARTIFACT_SCHEMA, ArtifactContractError, ArtifactFile,
    ArtifactVerification, InternalArtifactDescriptor,
)

__all__ = [
    "ARTIFACT_SCHEMA", "ArtifactContractError", "ArtifactFile",
    "ArtifactVerification", "InternalArtifactDescriptor",
]

from .discovery import (
    ArtifactDiscoveryError, ArtifactDiscoveryReport, ArtifactUnsupportedError, DiscoveredArtifact,
    DiscoveryIssue, discover_internal_artifacts, resolve_internal_artifact,
)

__all__ += [
    "ArtifactDiscoveryError", "ArtifactDiscoveryReport", "ArtifactUnsupportedError", "DiscoveredArtifact",
    "DiscoveryIssue", "discover_internal_artifacts", "resolve_internal_artifact",
]
