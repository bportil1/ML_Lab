# HDM-02 — ML_Lab Structured-Value Intake and Source Binding

**Status:** Offline implementation and tests for opt-in, read-only per-cell JSON inspection. Requires PAH_Shared **HDM-01**, and ML_Lab **HDM-00** when replaying incremental patches. **Not** a UI, subtree extraction implementation, child relation database, or data publication workflow.

## Interfaces

```python
from ml_lab.data import (
    resolve_matrix_source, inspect_owned_structured_cell,
    inspect_selected_structured_cell,
)

# Only pass `path` after the application's existing project/path authorization.
source = resolve_matrix_source(path, header_mode='present')
inspection = inspect_owned_structured_cell(
    path, row_id=source['rows'][0]['id'],
    column_id=source['columns'][1]['id'],
    expected_source=source['source'], header_mode='present',
    include_children=True,  # optional: direct children only
)

# In a project context, prefer the existing pinned-dataset authorization path:
# inspection = inspect_selected_structured_cell(
#     store, verified_selection, row_id=row_id, column_id=column_id,
#     expected_source=source['source'],
# )
```

- `ml_lab.structured-cell-inspection@1` results carry `status`, exact decoded `original_text` (including whitespace and newlines), text SHA-256, authoritative full owner `source` identity, row/column IDs, diagnostics, and an HDM-01 `hierarchical_matrix` reference when JSON is valid and representable.
- JSON parsing is **explicit per cell**. No automatic JSON conversion during normal CSV/TSV intake, no row explosion, no scientific sample inference, no matrix mutation, no persistence or network operations.
- JSON objects, arrays, heterogeneous children, JSON scalars and explicit JSON `null` receive typed HDM-01 root nodes. Root `child_count` and an opaque owner `children_ref` expose a navigable *reference*, not a materialized child table.
- `include_children=True` loads only immediate child descriptors (e.g., four array elements containing six attributes each), not every descendant. Its caller explicitly opts into materializing that one level. `include_children=False` (default) produces only the root descriptor; proper pagination and recursive owner resolution are **HDM-03**.
- Identity tokens are derived from source revision, row ID, column ID and **typed structural path**, not display labels. Object key `"0"` and array index `0` remain different; escape characters are handled by the shared HDM-01 pointer utility. These are opaque **references, not capabilities**: future resolvers must reauthorize and revalidate against the owner source.
- Malformed JSON, duplicate keys, `NaN`/`Infinity`, nonfinite exponent overflow, empty text and ordinary non-JSON text are reported as `invalid_json` with the original decoded text unchanged. Nothing is silently repaired.
- Valid JSON that cannot be represented by the shared contract (e.g. direct child property name containing `\u0000`) is `unrepresentable_structure`, **not** falsely classified as invalid JSON. Nontext native source-null values are not treated as JSON literal `null`.
- Out-of-range JSON integer values do not receive unsafe portable inline numbers. The original text is preserved for exact subsequent resolution. The current parser uses Python floating point for ordinary JSON fractions; do not infer arbitrary-decimal numeric fidelity from a preview.
- Existing XML collection occurrence links remain owner metadata; no fabricated child-matrix links are inferred from source path-like titles. HDM-10 will bridge verified XML relations.

## Current limitations and dependency sequence

This is a headless integration boundary. A future owner-backed child resolver (HDM-03) must use the pinned source, typed path and checked token to retrieve descendants. The current owner CSV/TSV reader resolves full source snapshots; efficient streaming, paging, very deep JSON parsing and bounded-memory reads belong to HDM-11. Python's parser reports `parse_resource_error` for depth/integer conversion limits rather than truncating data or calling the source malformed. No arbitrary application-wide ceiling was added.

The `pah_shared.table_view` scalar contract is unchanged. PAH_Shared is not modified by this sprint. The PAH host's module installation, workspace and registration flows are untouched.

## Focused validation

From the ML_Lab repository root (replace `PATH_TO_PAH_SHARED` with the independently checked-out source that contains HDM-01):

```bash
PYTHONPATH="src:$PATH_TO_PAH_SHARED/src" python -m pytest -q \
    tests/test_hdm02_structured_intake.py \
    tests/test_hdm00_structured_gate.py \
    tests/test_data_matrix_05b.py \
    tests/test_data_matrix_05c.py \
    tests/test_ml_col_02.py
```

All fixture data and expected results are synthetic, local, and offline. These tests are not a claim of live browser/PAH integration or complete compatibility with unprovided repository revisions.
