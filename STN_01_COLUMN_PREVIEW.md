# STN-01 — Embedded test column preview

The source matrix now offers an **Embedded test records** panel. Choose a
source column and select **Preview column**. The paged view shows source row
numbers, parse status, direct list length, the number of entries with a scalar
`@ID`, and a short ID preview. **Inspect cell** opens the existing hierarchical
cell browser for list values.

The preview reads the original source revision, even if the working matrix
has pending edits. It uses the signed source route and rejects changed source
revisions. It does not modify the source, change the active dataset, or publish
an artifact. The existing matrix owner currently reads the complete source
into memory; paging limits the response and the number of cells parsed for
this preview. Whole-column memory and timing measurements remain STN-13 work.

Blank cells, nulls, invalid JSON, non-list JSON, mixed lists and parser resource
errors have distinct statuses. String IDs retain leading zeros. Numeric IDs
are shown as decoded JSON values. The preview examines direct list entries
only and displays IDs from the first eight entries, with truncation indicated.
Full cell contents remain available through the existing inspector.

STN-02 will define occurrence and type identity. STN-03 will interpret
source-defined test relationships. This patch does not infer edges from list
order or ID spelling.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The STN-01 unit tests exercise the real CSV owner reader and substitute the
Shared snapshot validator. A running ML_Lab/PAH_Shared installation is needed
for browser acceptance.
