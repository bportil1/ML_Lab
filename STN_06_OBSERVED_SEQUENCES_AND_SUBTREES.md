# STN-06 — Observed sequences and rooted subtrees

Build the dataset network from the chosen test-list column and relationship
rules. Open **Sequences and subtrees** in the network browser. Choose
**Ordered runs** or **Rooted subtrees** to rank patterns by occurrence count.
Select a pattern to trace its source rows and inspect its members. Source
occurrence inspection opens the original JSON at the recorded path.

## Definitions

* An ordered run is a maximal sequence of at least two adjacent identified
  instances under a selected sequence rule. A gap or an unidentified entry
  splits the run. Runs never cross source lists or rows. The rule's field
  participates in the pattern identity. Shorter subsequences are not counted
  separately in this patch.
* A rooted subtree contains the root and all identified descendants reachable
  through selected nested rules in that source row. Each identified occurrence
  can be a root, including a leaf. Signatures include the test type and the
  relative source paths of children, so field names, array positions, and
  child order matter. Unselected fields and unidentified objects do not become
  nodes. With no nested rules selected, no subtrees are reported.
* Occurrence count counts each matching run or root. Row count counts distinct
  source rows containing the pattern. One row can contribute multiple
  occurrences. A path in the merged type network does not establish that a
  sequence or subtree occurred in a source row.
* Depth is the number of nested edges from the root to the deepest member.
  Pattern members are paged using a representative occurrence. Source traces
  retain exact row and occurrence references.

## Implementation and limits

The endpoint checks the source revision and the selected rule list. It builds
patterns from occurrence relationships and uses stable signatures for matching
structures. Results and member lists are paged. The browser currently rebuilds
the index and patterns for each request. Memory and latency on large datasets
remain subject to STN-13 measurement. The pattern browser is a list and source
trace view. Graph highlighting and visual subtree selection remain to be
implemented in subsequent work.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The tests use the real CSV owner reader with the Shared snapshot validator
substituted. Browser acceptance requires the installed ML_Lab/PAH_Shared UI.
