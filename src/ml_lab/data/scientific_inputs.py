"""Scientific consumers of verified matrix publications.

Keep the canonical lossless frame separate from numerical model input. Legacy
CSV loaders keep their former pandas behavior for ordinary files. A manifest
is never an optional hint: damaged or missing registered metadata fails closed.
"""
from __future__ import annotations

from typing import Sequence

from ml_lab.core.io import local_csv_path

NUMERIC_TYPES = frozenset({'continuous', 'discrete', 'count', 'duration'})
NONNUMERIC_TYPES = frozenset({'nominal', 'ordinal', 'binary', 'identifier', 'free_text',
                              'date', 'timestamp', 'time_of_day'})


def _forbids_numeric(spec):
    semantic = spec.get('statistical_type')
    # A binary field already stored as a number/boolean is explicitly encoded;
    # do not invent numeric encodings for textual or other categorical states.
    return (semantic in NONNUMERIC_TYPES and not
            (semantic == 'binary' and spec.get('kind') in ('integer', 'number', 'boolean')))


def _numeric_series(series, *, matrix_column):
    """Do not silently turn an observed value into missing model input."""
    import pandas as pd
    converted = pd.to_numeric(series, errors='raise')
    if matrix_column and (series.notna() & converted.isna()).any():
        raise ValueError(f'Matrix column {series.name!r} contains observed values that convert to missing; '
                         'explicitly resolve those values in the working matrix before numerical modeling')
    return converted


def numeric_model_columns(frame, columns: Sequence[str]):
    """Explicit numeric model selection; never reinterpret a declared category.

    Unspecified values can be explicitly selected for numerical modeling. This
    conversion is a model input operation, not an edit of the source matrix.
    Existing callers still enforce their own finite/missing-value policy.
    """
    from .matrix_profile import _suggest
    for name in columns:
        spec = frame.attrs.get('matrix_columns', {}).get(name, {})
        if _forbids_numeric(spec):
            raise ValueError(f'Matrix column {name!r} is declared {spec["statistical_type"]}; '
                             'select a numeric feature or create an explicitly encoded dataset')
        if (spec.get('kind') == 'text' and spec.get('statistical_type', 'unspecified') == 'unspecified'
                and _suggest(name, frame[name].dropna().tolist())['statistical_type'] == 'identifier'):
            raise ValueError(f'Matrix column {name!r} appears identifier-like; explicitly encode a numeric feature first')
    specs = frame.attrs.get('matrix_columns', {})
    return frame.loc[:, list(columns)].apply(
        lambda series: _numeric_series(series, matrix_column=series.name in specs))


def read_model_table(path, *, preserve_columns: Sequence[str] = (), require_numeric_features: bool = False):
    """Read legacy model CSV inputs, or interpret a verified matrix publication.

    In the latter case keep explicitly categorical columns and requested labels
    lossless. Numeric storage or an all-observed numeric suggestion can be
    converted for model use; no tokens are inferred as missing. Metadata columns
    are omitted by default but remain addressable by explicitly named callers.
    """
    import pandas as pd
    from .matrix_registration import has_matrix_manifest, registered_matrix_frame
    from .matrix_profile import _suggest

    path = local_csv_path(path)
    if not has_matrix_manifest(path):
        return pd.read_csv(path)
    frame = registered_matrix_frame(path)
    specs = frame.attrs['matrix_columns']
    keep = set(preserve_columns)
    result = frame.drop(columns=[name for name, spec in specs.items()
                                 if spec['predictor_metadata'] and name not in keep]).copy()
    for name in result.columns:
        if name in keep:
            continue
        spec = specs[name]
        declared = spec.get('statistical_type', 'unspecified')
        if _forbids_numeric(spec):
            continue
        values = result[name].dropna().tolist()
        numeric = declared in NUMERIC_TYPES or spec['kind'] in ('integer', 'number', 'boolean')
        if declared == 'unspecified' and spec['kind'] == 'text':
            numeric = _suggest(name, values)['statistical_type'] in NUMERIC_TYPES and '' not in values
        if numeric:
            result[name] = _numeric_series(result[name], matrix_column=True)
    if require_numeric_features:
        for name in result.columns:
            if name not in keep and not pd.api.types.is_numeric_dtype(result[name]):
                raise ValueError(f'Matrix feature {name!r} must be numeric; select numeric features or explicitly encode categorical values')
    return result
