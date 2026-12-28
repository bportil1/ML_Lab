"""STN-02: source-bound test occurrences and exact test-type identities.

Direct list objects and nested objects carrying @ID are candidate instances.
Their paths remain source-bound. No edges or parent relationships are inferred.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json

from ml_lab.structured.object import _reject_json_constant, _unique_json_pairs
from .hierarchical_extraction import _JsonNumberLexeme, _serialize_json_lexemes
from .matrix_owner import MatrixSourceError, resolve_matrix_source

SCHEMA = "ml-lab.structured-test-identity@1"
DIAGNOSTIC_EXAMPLES = 20
ID_LABEL_CHARS = 160


def _digest(parts):
    encoded = json.dumps(parts, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _binding(source):
    return {key: source[key] for key in ("owner", "artifact_id", "revision")}


def _parse(raw, *, lexemes=False):
    number = _JsonNumberLexeme if lexemes else Decimal
    return json.loads(raw, object_pairs_hook=_unique_json_pairs, parse_constant=_reject_json_constant,
                      parse_int=number, parse_float=number)


def _type_identity(value):
    """Return an exact typed identity; JSON numbers compare by decimal value."""
    if isinstance(value, str) and value != "":
        parts = ["string", value]
        label = json.dumps(value, ensure_ascii=True)
    elif isinstance(value, Decimal) and value.is_finite():
        sign, digits, exponent = value.as_tuple()
        digits = list(digits)
        if not any(digits):
            sign, digits, exponent = 0, [0], 0
        else:
            while digits[-1] == 0:
                digits.pop()
                exponent += 1
        parts = ["number", sign, digits, exponent]
        label = str(value)
    else:
        return None
    return "test-type:" + _digest(parts), parts[0], label


def _occurrence_id(source, column_id, row_id, path):
    return "test-occurrence:" + _digest([_binding(source), column_id, row_id, list(path)])


def _valid_path(path):
    return (isinstance(path, list) and bool(path) and type(path[0]) is int and path[0] >= 0
            and all(type(part) is str or (type(part) is int and part >= 0) for part in path))


def _walk_path(value, path):
    for part in path:
        if type(part) is int and isinstance(value, list) and part < len(value):
            value = value[part]
        elif type(part) is str and isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise MatrixSourceError("Occurrence path does not exist in the source cell")
    return value


@dataclass(frozen=True)
class TestOccurrence:
    occurrence_id: str
    type_id: str | None
    identity_status: str
    row_id: str
    row_number: int
    path: tuple


@dataclass
class TestIndex:
    source: dict
    column: dict
    total_rows: int
    types: dict
    by_type: dict
    diagnostics: dict
    diagnostic_examples: list
    occurrence_count: int
    list_rows: tuple


def _column(snapshot, column_id):
    column = next((c for c in snapshot["columns"] if c["id"] == column_id), None)
    if column is None:
        raise MatrixSourceError("Selected column does not exist in this source revision")
    return column


def build_test_index(snapshot, column_id):
    """Index source references, retaining no decoded attribute payloads."""
    column = _column(snapshot, column_id)
    source = snapshot["source"]
    types, by_type, diagnostics, examples = {}, {}, Counter(), []
    count = 0
    list_rows = []

    def issue(status, row_id, row_number, path=None):
        diagnostics[status] += 1
        if len(examples) < DIAGNOSTIC_EXAMPLES:
            examples.append({"status": status, "row_id": row_id, "row_number": row_number,
                             "path": list(path) if path is not None else None})

    for row_number, row in enumerate(snapshot["rows"], 1):
        row_id = row["id"]
        raw = row["values"].get(column_id)
        if not isinstance(raw, str) or not raw.strip():
            issue("null_or_absent_cell" if raw is None else "unsupported_value"
                  if not isinstance(raw, str) else "empty_cell", row_id, row_number)
            continue
        try:
            items = _parse(raw)
        except RecursionError:
            issue("parse_resource_error", row_id, row_number)
            continue
        except (ValueError, TypeError, UnicodeError, OverflowError, InvalidOperation):
            issue("invalid_json", row_id, row_number)
            continue
        if not isinstance(items, list):
            issue("not_list", row_id, row_number)
            continue
        list_rows.append((row_id, row_number))
        # Scan nested containers for objects with @ID. Direct list objects
        # without an ID remain inspectable as unidentified occurrences.
        stack = [((i,), item) for i, item in reversed(list(enumerate(items)))]
        while stack:
            path, item = stack.pop()
            if isinstance(item, list):
                if len(path) == 1:
                    issue("non_object_entry", row_id, row_number, path)
                stack.extend((path + (i,), child) for i, child in reversed(list(enumerate(item))))
                continue
            if not isinstance(item, dict):
                if len(path) == 1:
                    issue("non_object_entry", row_id, row_number, path)
                continue
            stack.extend((path + (key,), child) for key, child in reversed(list(item.items()))
                         if key != "@ID" and isinstance(child, (dict, list)))
            if len(path) != 1 and "@ID" not in item:
                continue
            identity = _type_identity(item.get("@ID"))
            status = ("identified" if identity else "missing_id" if "@ID" not in item else
                      "null_id" if item["@ID"] is None else
                      "empty_id" if item["@ID"] == "" else "invalid_id")
            type_id = identity[0] if identity else None
            occurrence = TestOccurrence(_occurrence_id(source, column_id, row_id, path),
                                        type_id, status, row_id, row_number, path)
            by_type.setdefault(type_id, []).append(occurrence)
            count += 1
            if identity:
                if type_id not in types:
                    types[type_id] = {"type_id": type_id, "id_kind": identity[1],
                                      "id_text": identity[2][:ID_LABEL_CHARS],
                                      "id_text_truncated": len(identity[2]) > ID_LABEL_CHARS, "occurrence_count": 0,
                                      "record_count": 0, "_last_row": None}
                entry = types[type_id]
                entry["occurrence_count"] += 1
                if entry["_last_row"] != row_id:
                    entry["record_count"] += 1
                    entry["_last_row"] = row_id
            else:
                issue(status, row_id, row_number, path)
    for entry in types.values():
        del entry["_last_row"]
    return TestIndex(source, column, len(snapshot["rows"]), types, by_type, dict(diagnostics),
                     examples, count, tuple(list_rows))


def _page(items, offset, limit):
    if offset > len(items):
        raise MatrixSourceError("Index offset is outside the result")
    return {"total": len(items), "offset": offset, "limit": limit,
            "next_offset": offset + limit if offset + limit < len(items) else None,
            "previous_offset": max(0, offset - limit) if offset else None,
            "items": items[offset:offset + limit]}


def _inspect(snapshot, column_id, payload):
    _column(snapshot, column_id)
    row = next((r for r in snapshot["rows"] if r["id"] == payload["row_id"]), None)
    if row is None:
        raise MatrixSourceError("Occurrence source row does not exist")
    path = payload["path"]
    expected = _occurrence_id(snapshot["source"], column_id, row["id"], path)
    if payload["occurrence_id"] != expected:
        raise MatrixSourceError("Occurrence identity does not match its source position")
    try:
        raw = row["values"][column_id]
        items = _parse(raw, lexemes=True)
        if not isinstance(items, list):
            raise MatrixSourceError("Occurrence source is not a list")
        item = _walk_path(items, path)
        if not isinstance(item, dict) or (len(path) != 1 and "@ID" not in item):
            raise MatrixSourceError("Path does not identify a test occurrence")
        text = _serialize_json_lexemes(item)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise MatrixSourceError(f"Cannot inspect source occurrence: {exc}") from exc
    return {"schema": SCHEMA, "mode": "inspect", "source": snapshot["source"],
            "column_id": column_id, "row_id": row["id"], "path": path,
            "occurrence_id": expected, "instance_json": text}


def request_test_identity(path, payload, *, header_mode="auto", collection_manifest=None):
    """Owner-authorized paged index or exact occurrence inspection."""
    if not isinstance(payload, dict) or not isinstance(payload.get("source"), dict):
        raise MatrixSourceError("An exact source identity is required")
    column_id = payload.get("column_id")
    if not isinstance(column_id, str) or not column_id:
        raise MatrixSourceError("A source column ID is required")
    mode = payload.get("mode")
    common = {"source", "column_id", "mode"}
    if mode == "inspect":
        if (set(payload) != common | {"row_id", "path", "occurrence_id"}
                or not isinstance(payload["row_id"], str) or not isinstance(payload["occurrence_id"], str)
                or not _valid_path(payload["path"])):
            raise MatrixSourceError("Invalid occurrence selection")
    elif mode in ("types", "occurrences"):
        fields = common | {"offset", "limit"} | ({"type_id"} if mode == "occurrences" else set())
        if (set(payload) != fields or type(payload["offset"]) is not int or payload["offset"] < 0
                or type(payload["limit"]) is not int or not 1 <= payload["limit"] <= 100
                or (mode == "occurrences" and payload["type_id"] is not None
                    and not isinstance(payload["type_id"], str))):
            raise MatrixSourceError("Invalid index page")
    else:
        raise MatrixSourceError("Unknown test identity request")
    snapshot = resolve_matrix_source(path, expected_source=payload["source"],
                                     header_mode=header_mode, collection_manifest=collection_manifest)
    if mode == "inspect":
        return _inspect(snapshot, column_id, payload)
    index = build_test_index(snapshot, column_id)
    if mode == "types":
        items = sorted(index.types.values(), key=lambda t: (-t["occurrence_count"], t["type_id"]))
    else:
        type_id = payload["type_id"]
        if type_id is not None and type_id not in index.types:
            raise MatrixSourceError("Unknown test type in this source column")
        items = index.by_type.get(type_id, [])
    page = _page(items, payload["offset"], payload["limit"])
    if mode == "occurrences":
        page["items"] = [asdict(item) for item in page["items"]]
    return {"schema": SCHEMA, "mode": mode, "source": index.source, "column": index.column,
            "summary": {"rows": index.total_rows, "types": len(index.types),
                        "occurrences": index.occurrence_count,
                        "unidentified_occurrences": len(index.by_type.get(None, [])),
                        "diagnostics": index.diagnostics, "diagnostic_examples": index.diagnostic_examples,
                        "diagnostic_examples_truncated": sum(index.diagnostics.values()) > len(index.diagnostic_examples)},
            **page}
