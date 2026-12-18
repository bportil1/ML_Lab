# HDM-00 — ML_Lab source and extraction fixtures

**Snapshot:** `ML_Lab-main(4)(1).zip` (uploaded 2026-12-18).
**ZIP SHA-256:** `e0b360e898d33734772385a0cb327684655f6350851e0d6a3a8bdeda58fcc9ec`.
**Sprint status:** HDM-00 only. No nested-cell extraction, selection or derived DataMatrix publication implemented.

## Canonical offline examples

`tests/fixtures/hdm00/nested_cells.csv` is a real CSV matrix with 9 rows and a `program_events` text column. `r-events` has four `eop0`–`eop3` objects (attribute6 is an array); `r-mixed` has varied types and escaped JSON Pointer keys; the remaining rows cover empty array, explicit JSON null, invalid JSON, duplicate keys, non-finite constants, unstructured text, and blank text. Input file SHA-256: `06ea7c39686c15b3d51c4e6bad96610c0baf991be1a67bb70998689854bdb0af`.

`tests/fixtures/hdm00/expectations.json` records the source → row → column → JSON Pointer → node-kind/value mapping. Its `future_subtree_examples` specifies expected complete descendants for the later HDM-06 milestone, **not** an existing extraction function. The `project/projects/proj1` column header is a header-only path and must not be treated as record ancestry. An absent object property differs from explicit JSON `null` and an empty string; CSV alone cannot encode that distinction.

`tests/fixtures/hdm00/xml/a.xml` and `b.xml` prove existing explicit collection with a `tags` child table preserves `__source_record_id` and `__source_parent_id` links, including records with zero children. These verified links are not inferred from similarly named columns. Source XML bytes must remain unchanged.

## Current baseline and missing functionality

- `ml_lab.ui.structured_workbench.read_source` opens a CSV as tabular scalar text, even if a cell contains JSON syntax. It has source-revision verification, but no automatic nested-cell navigation.
- `ml_lab.structured.adapters.json_data.JSONAdapter` can *explicitly* parse strict JSON text and produce JSON Pointer-based tree nodes, rejecting duplicate keys and nonfinite values. It is not yet wired to matrix cells or subtree extraction.
- XML collection can export linked child datasets with verified occurrence identity. `ml_lab.data.xml_null_export.read_null_aware_collection_table` requires the correct manifest for each child table. This is a separate relational pathway, not yet one general HDM interface.
- Current implementation must not claim lossless materialization of arbitrary deep JSON; JSONAdapter canonical hashing/serialization has Python recursion limitations despite iterative node traversal. HDM-11 should address large/deep processing and explicit owner resource budgets without arbitrary global caps.

## Next implementation integration

After HDM-01 defines a shared versioned structured-value and node/child reference, HDM-02 can add explicit per-cell JSON inspection with strict parse diagnostics, unchanged original text and source bindings. HDM-03/04 will handle lazy tree navigation and table projections; HDM-05/06 selection and lossless extraction; HDM-07/08 derived matrices and subtree projections. Keep scientific sample assumptions separate.

**Run offline from repository root:**

```bash
PYTHONPATH=src python -m pytest -q tests/test_hdm00_structured_gate.py tests/test_structured_single_file_intake.py tests/test_iaw13b_nested_optional_fields.py tests/test_wcs11_relational_intake.py
```
