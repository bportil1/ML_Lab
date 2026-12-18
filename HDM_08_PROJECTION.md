# HDM-08 — ML_Lab Explicit Subtree Projection

Starting from a selected matrix cell, use **Inspect structured cell**, select
one or more disjoint subtrees, and choose **Extract selected subtrees**.
The detached extraction browser now includes **Subtree projection (temporary)**:

1. Select which compatible extraction roots to include.
2. Choose attributes/fields and use **↑/↓** to set exact output column order.
3. Optionally enable **Include only checked records** and check individual
   source records across the paginated list. Selections are explicit, not
   inferred from the contents of values such as `"TEST Failed."`.
4. **Preview selected projection** shows only a page; **Materialize complete
   projected DataMatrix** creates the full in-memory temporary result.
5. Select **Inspect** on a projected cell to navigate nested objects or arrays
   in the standard shared hierarchical viewer.

The original source cell and detached extract are unchanged throughout. The
projection is **not** exported, saved, or registered as a new project dataset.
HDM-09 will implement persistent artifacts. Combining roots requires an
identical field schema; the UI reports an error if a root is incompatible.

## Owner API

`browse_owned_structured_cell(trusted_path, payload, ...)` supports:

- `projection_preview`: `{artifact, plan, offset, limit}`
- `projection_materialize`: `{artifact, plan}`
- `projection_browse`: `{artifact, plan, root_index, row_segment, column_key,
  browse:{mode, source, row_id, column_id, ...}}`

The server-side owner revalidates the complete detached artifact, recipe,
row/column identities and source revision for each request; the user does not
supply a trusted file path. The shared generic contract is specified in
PAH_Shared's root `HDM_08_PROJECTION.md`.

Offline validation:

```bash
PYTHONPATH="src:$HOME/cluster/PAH_Shared/src" python -m pytest -q \
  tests/test_hdm08_projection.py tests/test_hdm08_browser_local.py
```

`test_hdm08_browser_local.py` uses local Chromium with requests intercepted by
Python owner functions; it makes **no actual network requests**. Live Flask
route execution and PAH-host registration remain unverified.
