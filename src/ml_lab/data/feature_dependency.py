"""Read-only association matrices derived from A2 relationship records.

No statistical metric is recalculated in this display adapter. A missing value
means that A2 did not produce a valid estimate, not that the association is 0.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

METRIC_LABELS = {
    'normalized_mutual_information': 'Normalized MI',
    'mutual_information': 'Mutual information',
    'pearson': 'Pearson',
    'spearman': 'Spearman',
}
MATRIX_LIMITS = (8, 12, 20)  # legacy callers only; not an operation ceiling


def dependency_matrix(
    relationships: Sequence[Mapping[str, Any]], columns: Sequence[Mapping[str, Any]],
    *, metric: str = 'normalized_mutual_information', limit: int | None = None,
) -> dict[str, Any]:
    if metric not in METRIC_LABELS:
        raise ValueError('Unknown dependency metric')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Matrix size must be a positive integer or None')
    # Keep eligible columns even if no pair has enough overlapping observations.
    # Older reports without eligibility evidence use the historical linked set.
    linked = {str(item[side]) for item in relationships for side in ('left', 'right')}
    eligible = [str(column['name']) for column in columns
                if column.get('relationship_eligible', column['name'] in linked)]
    names = eligible[:limit]
    visible = set(names)
    by_pair = {frozenset((str(item['left']), str(item['right']))): item
               for item in relationships if item['left'] != item['right']}
    amplitudes = [abs(float(item[metric])) for item in relationships
                  if item.get(metric) is not None and
                  item['left'] in visible and item['right'] in visible
                  and math.isfinite(float(item[metric]))]
    peak = max(amplitudes, default=0.0)
    rows = []
    for left in names:
        cells = []
        for right in names:
            item = None if left == right else by_pair.get(frozenset((left, right)))
            val = item.get(metric) if item else None
            if val is not None and not math.isfinite(float(val)):
                val = None
            cells.append({
                'other': right,
                'value': float(val) if val is not None else None,
                'pair_count': int(item['pair_count']) if item else None,
                'strength': min(4, max(1, math.ceil(4 * abs(float(val)) / peak)))
                if val is not None and peak > 0 else 0,
                'sign': 'negative' if val is not None and float(val) < 0 else 'positive',
            })
        rows.append({'name': left, 'cells': cells})
    return {
        'metric': metric, 'metric_label': METRIC_LABELS[metric],
        'limit': limit, 'names': names, 'rows': rows,
        'eligible_column_count': len(eligible),
        'omitted_count': len(eligible) - len(names),
        'peak_magnitude': peak,
    }
