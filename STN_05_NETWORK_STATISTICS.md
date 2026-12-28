# STN-05 — Network-wide frequency statistics

Build the dataset network using the selected source column and relationship
rules. Select **Frequency statistics** in the network browser.

The summary includes type and relationship frequencies, source-row coverage,
and distributions of per-record structure. Select a metric in the summary
to view its frequency distribution. Type and edge views show counts and
prevalence. Edge frequencies link to their original occurrence traces.

## Definitions

* **Occurrence count** counts each identified instance or selected directed
  relationship occurrence. Repeated uses in one source row count separately.
* **Record prevalence** is the number of distinct source rows containing the
  type or edge divided by all source rows.
* **Valid-list prevalence** uses rows whose cell parsed as a JSON list as the
  denominator. Empty lists are included. Malformed, blank and non-list cells
  are excluded and reported.
* **Occurrence share** divides a type's count by all identified occurrences,
  or an edge's count by all selected relationship occurrences.
* **Record structure** is measured on the occurrence network within each valid
  list. Nodes are identified occurrences, edges are selected relationships,
  components use weak connectivity, and branching counts nodes with more than
  one distinct outgoing neighbor.
* **Depth** is the longest directed path in edges for an acyclic record.
  An isolated identified node has depth zero. Empty and cyclic records have
  no depth value and are excluded from the depth distribution.

A zero denominator produces an unavailable rate. Record metrics include
valid empty lists. Structural metrics never use paths created by merging
test types across records.

## Implementation

`build_test_statistics` returns the summary, type and edge frequencies,
record metrics and integer histograms. The signed source endpoint pages the
detail views and rechecks the source revision. The browser currently rebuilds
the statistics for each request. Large-input memory and latency measurements
remain STN-13 work.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The tests use the real CSV owner reader with the Shared snapshot validator
substituted. Browser acceptance requires the installed ML_Lab/PAH_Shared UI.
