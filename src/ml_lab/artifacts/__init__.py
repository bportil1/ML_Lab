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

from .publication import (
    PUBLICATION_SCHEMA, inspect_xml_collection_publication, publication_receipt_after_commit,
)

__all__ += [
    "PUBLICATION_SCHEMA", "inspect_xml_collection_publication",
    "publication_receipt_after_commit",
]

from .xml_collection_bundle import (
    BUNDLE_SCHEMA, UNION_SCHEMA, XMLCollectionAnalysisBundle,
    XMLCollectionBundleError, resolve_xml_collection_analysis_bundle,
)

__all__ += [
    "BUNDLE_SCHEMA", "UNION_SCHEMA", "XMLCollectionAnalysisBundle",
    "XMLCollectionBundleError", "resolve_xml_collection_analysis_bundle",
]

from .xml_column_mappings import (
    MAPPING_SCHEMA, XMLCollectionColumnMappingReport, XMLCollectionMappingError,
    resolve_xml_collection_column_mappings,
)

__all__ += [
    "MAPPING_SCHEMA", "XMLCollectionColumnMappingReport", "XMLCollectionMappingError",
    "resolve_xml_collection_column_mappings",
]

from .xml_hia_bridge import (
    BRIDGE_SCHEMA, XMLCollectionHIABridge, XMLCollectionHIABridgeError,
    resolve_xml_collection_hia_bridge,
)

__all__ += [
    "BRIDGE_SCHEMA", "XMLCollectionHIABridge", "XMLCollectionHIABridgeError",
    "resolve_xml_collection_hia_bridge",
]

from .analysis_publication import (
    SCHEMA as ANALYSIS_PUBLICATION_SCHEMA, inspect_analysis_publication, publish_analysis,
)

__all__ += ["ANALYSIS_PUBLICATION_SCHEMA", "inspect_analysis_publication", "publish_analysis"]

from .lifecycle import inspect_artifact_lifecycle

__all__ += ['inspect_artifact_lifecycle']
