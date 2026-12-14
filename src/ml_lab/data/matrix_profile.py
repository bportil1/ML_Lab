"""Lossless matrix-specific statistical type suggestions owned by ML_Lab.

Counts are the exact Shared profile counts. Suggestions inspect all observed
values without coercing source cells, assuming missing tokens, or using a
preview sample. They describe candidate types, not scientific declarations.
"""
from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
import math
import re

from .matrix_owner import resolve_matrix_source, MatrixSourceChanged, MatrixSourceError
from .profiling import _ID_NAME, _BOOLEAN_TRUE, _BOOLEAN_FALSE

_NUMERIC = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
_PADDED = re.compile(r'[+-]?0[0-9]+\Z')
_DATE = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}\Z')
_TIME = re.compile(r'[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?\Z')
_TIMESTAMP = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?\Z')
_PROVENANCE_IDS = {'__source_file', '__source_row', '__source_record_id', '__source_parent_id', '__parent_record'}


def _temporal(value: str) -> str | None:
    try:
        if _DATE.fullmatch(value):
            date.fromisoformat(value)
            return 'date'
        if _TIME.fullmatch(value):
            time.fromisoformat(value)
            return 'time_of_day'
        if _TIMESTAMP.fullmatch(value):
            datetime.fromisoformat(value.replace('Z', '+00:00'))
            return 'timestamp'
    except ValueError:
        pass
    return None


def _number(value: str) -> Decimal | None:
    if not _NUMERIC.fullmatch(value):
        return None
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def _suggest(name: str, values: list[str]) -> dict:
    # Empty text remains an observed state in Shared's counts. Exclude only
    # exact empty strings from type suggestion evidence, transparently.
    empty = sum(v == '' for v in values)
    observed = [v for v in values if v != '']
    n = len(observed)
    suffix = (f' {empty} empty text observations excluded only from type inference; '
              'they remain observed in the profile.' if empty else '')

    def result(kind: str, reason: str) -> dict:
        return {'statistical_type': kind, 'reason': reason + suffix}

    if not n:
        return result('unspecified', 'No nonempty observed values for type inference.')
    unique = len(set(observed))
    if name in _PROVENANCE_IDS or (_ID_NAME.search(name) and n >= 2 and unique / n >= .8):
        return result('identifier', 'Identifier-like field name and/or explicit source provenance.')
    temporal = {_temporal(v) for v in observed}
    if len(temporal) == 1 and None not in temporal:
        return result(next(iter(temporal)), 'All nonempty observations match a valid ISO temporal form; no timezone or rollover is inferred.')
    if temporal != {None}:
        return result('unspecified', 'Mixed or incompatible temporal observations; explicit interpretation required.')
    tokens = {v.strip().lower() for v in observed}
    if tokens <= (_BOOLEAN_TRUE | _BOOLEAN_FALSE) and not tokens <= {'0', '1'}:
        return result('binary', 'All nonempty observations use recognized Boolean tokens.')
    numeric = [_number(v) for v in observed]
    if all(v is not None for v in numeric):
        if any(_PADDED.fullmatch(v) for v in observed) and all(re.fullmatch(r'[+-]?[0-9]+', v) for v in observed):
            return result('identifier', 'Zero-padded integer text suggests identifiers; no numeric coercion performed.')
        if all(v == v.to_integral_value() for v in numeric):
            return result('discrete', 'All nonempty values are finite integer-valued numeric text; statistical meaning remains a suggestion.')
        return result('continuous', 'All nonempty values are finite numeric text with nonintegral observations; statistical meaning remains a suggestion.')
    if any(v is not None for v in numeric):
        return result('unspecified', 'Mixed numeric and nonnumeric observations; explicit interpretation required.')
    # Match the existing ML_Lab categorical cardinality heuristic, but do not
    # reinterpret ordinary text such as NA or literal missing-value markers.
    categorical_limit = max(20, min(100, int(math.sqrt(n) * 2)))
    if unique <= categorical_limit or unique / n <= .2:
        return result('nominal', 'Observed text cardinality suggests categorical states; no ordinal meaning is inferred.')
    return result('free_text', 'High-cardinality text; no categorical or ordinal meaning is inferred.')


def profile_owned_matrix(path, *, expected_file_sha256: str | None = None,
                         collection_manifest=None, header_mode: str = "auto") -> dict:
    """Resolve an authorized complete matrix and return only profile metadata."""
    snapshot = resolve_matrix_source(path, collection_manifest=collection_manifest, header_mode=header_mode)
    if expected_file_sha256 is not None and snapshot['source']['file_sha256'] != expected_file_sha256:
        raise MatrixSourceChanged('Matrix source changed; reopen the source page')
    return profile_matrix_snapshot(snapshot)


def profile_matrix_snapshot(snapshot: dict) -> dict:
    """Owner inference for a complete original or replayed working snapshot."""
    from pah_shared import matrix_column_profile
    inference = {}
    for col in snapshot['columns']:
        if not col['visible'] or col['kind'] != 'text':
            continue
        cid = col['id']
        values = [row['values'][cid] for row in snapshot['rows']
                  if cid in row['values'] and row['values'][cid] is not None]
        inference[cid] = _suggest(col['title'], values)
    try:
        return matrix_column_profile(snapshot, inference=inference)
    except TypeError as exc:
        raise MatrixSourceError('Column inspection requires PAH_Shared DATA-MATRIX-05C or later') from exc
