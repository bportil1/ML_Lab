"""IAW-05: exact export-column identities captured by existing C5/C7 registries.

The registry has already resolved namespace prefixes, source aliases, and
collisions before this information is published. Never derive these identities
from the human-readable delimited-file header.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

COLUMN_LINEAGE_SCHEMA = "ml-lab.xml-collection-column-lineage@1"


def _records(headers: Mapping[str, tuple[Any, ...]]) -> list[dict[str, Any]]:
    records = []
    for name, identity in headers.items():
        strategy, branch, field_ids, element_paths = identity
        records.append({
            "column": name,
            "strategy": strategy,
            "branch_canonical_path": branch,
            "field_ids": list(field_ids),
            "source_element_canonical_paths": list(element_paths),
        })
    return records


def build_xml_collection_column_lineage(
    main_headers: Mapping[str, tuple[Any, ...]],
    children: Mapping[str, Mapping[str, tuple[Any, ...]]],
) -> dict[str, Any]:
    """Snapshot the *already verified* exporter registrations before commit.

    Excludes source/record/parent/output IDs, nested occurrence metadata and Comments, which are provenance,
    not measurement columns. Child __parent_record is marked as a link, not
    a measured XML variable.
    """
    return {
        "schema": COLUMN_LINEAGE_SCHEMA,
        "main": _records(main_headers),
        "children": [
            {"name": name, "columns": _records(headers)}
            for name, headers in children.items()
        ],
        "semantics": "producer_registered_canonical_column_identities",
    }
