"""ML_Lab's opt-in bridge to the shared universal matrix exchange contract.

This is a headless exchange boundary, not dataset registration. Owner-backed
snapshot resolution and persistence are subsequent integration milestones.
Existing ordinary CSV/TSV and XML collection readers are not changed.
"""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO


def _contract():
    try:
        from pah_shared import (MATRIX_EXPORT_SCHEMA, MATRIX_NULL_ENCODING_SCHEMA,
                                matrix_workbench_export, decode_matrix_delimited_records)
    except ImportError as exc:
        raise ValueError('Universal matrix exchange requires PAH_Shared DATA-MATRIX-05A or later') from exc
    return MATRIX_EXPORT_SCHEMA, MATRIX_NULL_ENCODING_SCHEMA, matrix_workbench_export, decode_matrix_delimited_records


def export_working_matrix(snapshot: dict, request: dict) -> dict:
    """Finalize an owner-supplied complete matrix with explicit missing tokens."""
    _, encoding, export, _ = _contract()
    return export(snapshot, request, value_encoding=encoding)


def decode_working_matrix_export(payload: dict) -> dict:
    """Decode an explicit Shared export after verifying its UTF-8 text checksum.

    Return typed rows, stable identities and manifest provenance. No path is
    opened and no dataset is created or registered. The checksum detects text
    mismatch; it does not authenticate the manifest or authorize source reuse.
    """
    schema, _, _, decode = _contract()
    if not isinstance(payload, dict) or payload.get('schema') != schema:
        raise ValueError('Unsupported matrix export payload')
    text, manifest = payload.get('text'), payload.get('manifest')
    if not isinstance(text, str) or not isinstance(manifest, dict):
        raise ValueError('Matrix export requires text and manifest')
    fmt = manifest.get('format')
    if fmt not in ('csv', 'tsv') or manifest.get('encoding') != 'utf-8':
        raise ValueError('Unsupported matrix export format or encoding')
    if sha256(text.encode('utf-8')).hexdigest() != manifest.get('sha256'):
        raise ValueError('Matrix export checksum mismatch')
    # ML_Lab's data package already enables the platform CSV field-size maximum.
    reader = csv.reader(StringIO(text, newline=''), delimiter=',' if fmt == 'csv' else '\t', strict=True)
    try:
        return decode(reader, manifest)
    except csv.Error as exc:
        raise ValueError('Malformed matrix export text') from exc
