"""STN-01: read-only preview of a user-selected embedded test-list column.

Only direct list entries are inspected here. Relationship and type identity
semantics are resolved by later stages. The source matrix remains authoritative.
"""
from __future__ import annotations

import json

from .hierarchical_intake import _strict_json
from .matrix_owner import MatrixSourceError, resolve_matrix_source

SCHEMA = "ml-lab.structured-test-column-preview@1"
ID_PREVIEW_SIZE = 8
ID_DISPLAY_CHARS = 120


def _cell_preview(raw):
    result = {"status": None, "entry_count": None, "object_count": None,
              "identified_count": None, "ids": [], "ids_truncated": False}
    if not isinstance(raw, str):
        return {**result, "status": "source_null" if raw is None else "unsupported_value"}
    if not raw.strip():
        return {**result, "status": "empty_cell"}
    try:
        value = _strict_json(raw)
    except RecursionError:
        return {**result, "status": "parse_resource_error"}
    except (ValueError, TypeError, UnicodeError, OverflowError) as exc:
        limited = "integer string conversion" in str(exc) and "limit" in str(exc)
        return {**result, "status": "parse_resource_error" if limited else "invalid_json"}
    if not isinstance(value, list):
        return {**result, "status": "not_list"}
    objects = sum(isinstance(item, dict) for item in value)
    identified = 0
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        identifier = item.get("@ID")
        # String IDs retain leading zeros. Numbers are displayed as decoded
        # JSON values; this preview does not establish identity equivalence.
        # Missing, null, empty and boolean IDs are not counted.
        if type(identifier) not in (str, int, float) or identifier == "":
            continue
        identified += 1
        if position < ID_PREVIEW_SIZE:
            text = json.dumps(identifier, ensure_ascii=False, allow_nan=False)
            result["ids"].append({"position": position, "text": text[:ID_DISPLAY_CHARS],
                                  "truncated": len(text) > ID_DISPLAY_CHARS})
    return {**result, "status": ("empty_list" if not value else
                                 "list_of_objects" if objects == len(value) else "mixed_list"),
            "entry_count": len(value), "object_count": objects, "identified_count": identified,
            "ids_truncated": len(value) > ID_PREVIEW_SIZE}


def _preview_snapshot(snapshot, column_id, offset, limit):
    column = next((c for c in snapshot["columns"] if c["id"] == column_id), None)
    if column is None:
        raise MatrixSourceError("Selected column does not exist in this source revision")
    rows = snapshot["rows"]
    page = []
    for index in range(offset, min(offset + limit, len(rows))):
        row = rows[index]
        preview = (_cell_preview(row["values"][column_id]) if column_id in row["values"]
                   else {"status": "absent_cell", "entry_count": None, "object_count": None,
                         "identified_count": None, "ids": [], "ids_truncated": False})
        page.append({"row_id": row["id"], "row_number": index + 1, **preview})
    return {"schema": SCHEMA, "source": snapshot["source"], "column": column,
            "total_rows": len(rows), "offset": offset, "limit": limit, "rows": page,
            "next_offset": offset + limit if offset + limit < len(rows) else None,
            "previous_offset": max(0, offset - limit) if offset else None}


def preview_structured_test_column(path, payload, *, header_mode="auto", collection_manifest=None):
    """Preview a page of the exact owner source. No source or workspace writes."""
    if (not isinstance(payload, dict) or set(payload) != {"source", "column_id", "offset", "limit"}
            or not isinstance(payload["source"], dict)
            or not isinstance(payload["column_id"], str) or not payload["column_id"]
            or type(payload["offset"]) is not int or payload["offset"] < 0
            or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100):
        raise MatrixSourceError("An exact source, column ID and valid preview page are required")
    snapshot = resolve_matrix_source(path, expected_source=payload["source"],
                                     header_mode=header_mode, collection_manifest=collection_manifest)
    if payload["offset"] > len(snapshot["rows"]):
        raise MatrixSourceError("Preview offset is outside the source")
    return _preview_snapshot(snapshot, payload["column_id"], payload["offset"], payload["limit"])
