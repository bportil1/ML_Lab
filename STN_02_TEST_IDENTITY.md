# STN-02 — Test types and source occurrences

The **Embedded test records** panel can now index the selected source column.
Choose **Index test types**, select a type to view its occurrences, and select
an occurrence to inspect its original JSON attributes. Unidentified objects
remain available for inspection.

## Identity rules

* Each direct list object is a candidate test instance. Nested objects carrying
  `@ID` are also indexed as candidates. Nested objects without `@ID` remain
  attributes. This rule identifies candidates only and creates no edges.
* Nonempty string IDs compare exactly. `"001"` and `"1"` are different types.
  JSON numbers compare by exact decimal value, so `1`, `1.0` and `1e0` share
  a type. The string `"1"` remains distinct from the number `1`.
* A source occurrence is identified by the source owner, artifact and revision,
  column ID, row ID, and typed path inside the cell. Repeated uses of one type
  have distinct occurrence identities, including repeats in the same row.
* Missing, null, empty and non-scalar IDs are recorded as unidentified
  occurrences. Invalid cells and non-object list entries are reported.
* Type summaries show total occurrences and distinct source rows. Type IDs
  identify equivalence within the selected column index. No cross-dataset join
  is performed.

Occurrence inspection reconstructs the selected JSON object from the verified
source. Numeric lexemes are retained. JSON whitespace may be normalized.
The original file remains unchanged.

## Boundaries

The index stores references and counts, not copies of all attribute objects.
The current matrix reader still loads the source in memory. Index requests
rebuild the index, so large-source latency and memory require measurement in
STN-13. The index does not infer parent-child or sequence relationships from
paths or ID spellings. STN-03 will establish the source-defined relationships.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The tests use the real CSV owner reader with the Shared snapshot validator
substituted. Browser acceptance requires the installed ML_Lab/PAH_Shared UI.
