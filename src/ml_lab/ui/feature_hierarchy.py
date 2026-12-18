"""Read-only navigation of paths encoded in column titles.

A path prefix describes a column group. It does not establish XML occurrence
identity, parent records, or statistical dependence.
"""
from __future__ import annotations

from .header_hierarchy import split_header
from ml_lab.structured import StructuredContractError


def column_hierarchy(names):
    """Build an ordered tree retaining exact column names for selection."""
    root = {"children": {}, "columns": [], "column_count": 0}
    for name in names:
        try:
            parts = split_header(name, "/") if "/" in name else (name,)
        except StructuredContractError:
            # A malformed or literal slash remains a selectable original name.
            parts = (name,)
        node = root
        node["column_count"] += 1
        for part in parts:
            node = node["children"].setdefault(part, {
                "label": part, "children": {}, "columns": [], "column_count": 0,
            })
            node["column_count"] += 1
        node["columns"].append(name)
    return root
