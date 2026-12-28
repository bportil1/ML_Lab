# STN-03 — Source-defined test relationships

In the matrix's **Embedded test records** panel, select the source column and
choose **Choose relationship rules**. The tool lists candidate rules found in
that column. Select one or more rules, then choose **Preview relationships**.
Selecting either endpoint opens its source attributes.

## Rules

* **Parent to child in field** connects an identified object to an identified
  object directly in the named field, or directly in that field's array.
* **Adjacent entries in source list** connects adjacent identified objects
  in the cell's root list.
* **Adjacent entries in field** connects adjacent identified objects in arrays
  stored under the named field.

Rules apply to every matching field in the selected column. Review the
source's meaning before selecting them. A field name or list position alone
does not prove a test transition. No rule is selected automatically.

Each edge retains its occurrence endpoints, source row, source path and rule
kind. Repeated test types remain separate occurrences. Edges never cross
source rows or bridge an unidentified or non-object entry. An unidentified
occurrence cannot be an endpoint in this patch.

## Implementation

`iter_test_relationships` yields the complete selected occurrence edges for
later dataset-network analysis. Exhaust the iterator to validate that every
selected rule has matches. The preview pages the response while counting all
matching edges and source rows. Source revisions are checked on each request.

The source matrix and index are currently rebuilt in memory for each request.
STN-13 remains responsible for measuring large-input latency and memory.
Rules are currently selected in the browser session; durable workflow
publication remains STN-12 work.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The tests exercise the CSV owner reader with the Shared snapshot validator
substituted. Browser acceptance requires the installed ML_Lab/PAH_Shared UI.
