# STN-07 — Partial paths and branching patterns

Build the dataset network and select **Partial paths and forks**. Browse paths
and forks, inspect their members, and trace matches back to source occurrences.
The browser initially shows patterns found in at least two source rows.
**Show all patterns** includes patterns found in only one row.

## Definitions

* A partial path follows two or more selected nested edges in one source
  occurrence tree. It can begin at any identified node and end at any
  descendant. Its identity includes the ordered test types and edge fields.
* A fork consists of a parent and two distinct direct child occurrences.
  Child roles include their fields and types. Their order and array positions
  are ignored for matching. Two children of the same type are valid. A parent
  with three children contributes three pairs.
* Occurrences count each matching path or child pair. Row counts count distinct
  source rows. Recurring means at least two rows, regardless of occurrence
  count. Unselected relationships and sequence edges do not contribute.
* Paths and forks can be parts of larger structures. This patch covers paths
  and two-child forks, not arbitrary branching subtree enumeration. No
  matches are inferred from paths in the merged type network.

## Processing

The endpoint checks the source revision and selected relationship rules.
Path signatures are extended incrementally. Mining visits ancestor/descendant
pairs and direct-child pairs, so deep or wide trees can require substantial
work. Distinct patterns are retained during each request. Large-input memory
and latency measurement remains STN-13 work. Browser graph highlighting remains
pending.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

Tests use the CSV owner reader with the Shared snapshot validator substituted.
Live browser acceptance requires the installed ML_Lab/PAH_Shared UI.
