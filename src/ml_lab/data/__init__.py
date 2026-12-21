"""Generic unknown-data intake and statistical profiling for ML Lab.

Data Lab supports CSV/TSV inventory, profiling, browsing, and explicit non-destructive
transformation recipes. XML sources can also be safely ingested into a structural artifact
without being treated as tabular until guided extraction is configured. Repeated XML branches can be assigned explicit one-to-many rules before preview/materialization. Raw source files
remain immutable by default.
"""

# Python's CSV reader defaults to a small field limit. ML_Lab processes complete
# local records, including long XML text cells. Use the platform's representable
# maximum rather than an application-specific rejection/truncation threshold.
import csv as _csv
import sys as _sys
_csv.field_size_limit(_sys.maxsize)

from .artifacts import load_persisted_profile, load_profile_run, persist_profile_run, recent_profile_runs
from .comparison import compare_files, compare_paths, save_comparison
from .intake import inspect_file, inspect_paths
from .xml_null_provenance import (
    XmlNullProvenanceError, catalog_xml_null_fields, preview_xml_null_provenance,
)
from .xml_ingest import XmlSafetyError, analyze_xml_structure, inspect_xml_structure, load_xml_structure
from .xml_collection import XmlCollectionInventory, XmlCollectionSource, inventory_xml_collection, save_xml_collection_inventory
from .xml_similarity import XmlCollectionComparison, compare_xml_collection, save_xml_collection_comparison
from .xml_selection import XmlSelectionError, build_xml_record_selection
from .xml_rules import XmlCollectionRuleError, build_xml_collection_plan, xml_collection_strategy_catalog
from .xml_preview import XmlPreviewError, preview_xml_tabularization
from .xml_materialize import XmlMaterializationError, materialize_xml_tabularization
from .xml_history import (
    compare_xml_extraction_recipes,
    load_xml_extraction_state,
    refresh_xml_extraction_history,
    register_xml_extraction,
    xml_extraction_family_id,
    xml_extraction_history_path,
)
from .xml_provenance import build_xml_extraction_recipe, persist_xml_extraction_provenance, regenerate_xml_extraction
from .profiling import profile_file, profile_paths
from .provenance import (
    describe_dataset,
    read_dataset_frame,
    load_provenance_event,
    logical_table_sha256,
    provenance_sidecar_path,
    save_lineage,
    trace_lineage,
)
from .reporting import save_inventory, save_profile, save_xml_structure
from .transform import apply_transformation, load_recipe, preview_transformation, transform_dataframe
from .table import read_table_page
from .matrix_edits import MatrixDraftError, commit_matrix_draft
from .matrix_exchange import export_working_matrix, decode_working_matrix_export
from .matrix_registration import register_owned_matrix
from .matrix_profile import profile_owned_matrix
from .matrix_owner import MatrixSourceError, MatrixSourceChanged, resolve_matrix_source, preview_owned_matrix, resolve_selected_matrix, finalize_owned_matrix
from .hierarchical_intake import (CELL_INSPECTION_SCHEMA, StructuredCellSelectionError,
                                  inspect_owned_structured_cell, inspect_selected_structured_cell)
from .hierarchical_publication import (
    publish_hierarchical_portable, publish_owned_hierarchical_selection,
    read_published_hierarchical_artifact, browse_published_hierarchical_artifact,
    import_local_hierarchical_bundle, list_published_hierarchical_artifacts,
)
from .types import (
    ColumnProfile,
    DataFileRecord,
    DataInventory,
    DataProfile,
    DataProfileCollection,
    DataQualityIssue,
    MalformedRow,
    XmlAttributeProfile,
    XmlElementProfile,
    XmlNamespace,
    XmlFieldCandidate,
    XmlRecordCandidate,
    XmlRecordSelection,
    XmlCollectionPlan,
    XmlCollectionRule,
    XmlRepeatedBranch,
    XmlPreviewColumn,
    XmlPreviewTable,
    XmlTabularPreview,
    XmlMaterializationResult,
    XmlStructureArtifact,
    RelationshipProfile,
)

__all__ = [
    "publish_hierarchical_portable", "publish_owned_hierarchical_selection",
    "read_published_hierarchical_artifact", "browse_published_hierarchical_artifact",
    "import_local_hierarchical_bundle", "list_published_hierarchical_artifacts",
    "MatrixDraftError",
    "commit_matrix_draft",
    "CELL_INSPECTION_SCHEMA",
    "StructuredCellSelectionError",
    "inspect_owned_structured_cell",
    "inspect_selected_structured_cell",
    "MatrixSourceError",
    "MatrixSourceChanged",
    "resolve_matrix_source",
    "resolve_selected_matrix",
    "preview_owned_matrix",
    "profile_owned_matrix",
    "export_working_matrix",
    "decode_working_matrix_export",
    "ColumnProfile",
    "compare_files",
    "compare_paths",
    "DataFileRecord",
    "DataInventory",
    "DataProfile",
    "DataProfileCollection",
    "DataQualityIssue",
    "describe_dataset",
    "read_dataset_frame",
    "MalformedRow",
    "XmlAttributeProfile",
    "XmlElementProfile",
    "XmlNamespace",
    "XmlFieldCandidate",
    "XmlRecordCandidate",
    "XmlRecordSelection",
    "XmlCollectionPlan",
    "XmlCollectionRule",
    "XmlRepeatedBranch",
    "XmlPreviewColumn",
    "XmlPreviewTable",
    "XmlTabularPreview",
    "XmlMaterializationResult",
    "XmlStructureArtifact",
    "XmlCollectionInventory",
    "XmlCollectionSource",
    "inventory_xml_collection",
    "save_xml_collection_inventory",
    "XmlCollectionComparison",
    "compare_xml_collection",
    "save_xml_collection_comparison",
    "XmlNullProvenanceError",
    "catalog_xml_null_fields",
    "preview_xml_null_provenance",
    "XmlSafetyError",
    "XmlSelectionError",
    "XmlCollectionRuleError",
    "XmlPreviewError",
    "XmlMaterializationError",
    "RelationshipProfile",
    "inspect_file",
    "analyze_xml_structure",
    "inspect_xml_structure",
    "load_xml_structure",
    "build_xml_record_selection",
    "build_xml_collection_plan",
    "xml_collection_strategy_catalog",
    "preview_xml_tabularization",
    "materialize_xml_tabularization",
    "compare_xml_extraction_recipes",
    "load_xml_extraction_state",
    "refresh_xml_extraction_history",
    "register_xml_extraction",
    "xml_extraction_family_id",
    "xml_extraction_history_path",
    "build_xml_extraction_recipe",
    "persist_xml_extraction_provenance",
    "regenerate_xml_extraction",
    "load_persisted_profile",
    "load_provenance_event",
    "logical_table_sha256",
    "load_profile_run",
    "inspect_paths",
    "profile_file",
    "profile_paths",
    "provenance_sidecar_path",
    "persist_profile_run",
    "read_table_page",
    "recent_profile_runs",
    "save_comparison",
    "save_inventory",
    "save_xml_structure",
    "save_profile",
    "save_lineage",
    "apply_transformation",
    "load_recipe",
    "preview_transformation",
    "trace_lineage",
    "transform_dataframe",
]
