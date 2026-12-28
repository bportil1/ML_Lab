# STN-10 — Source match highlighting

In **Sequences and subtrees** or **Partial paths and forks**, select
**Highlight** beside a pattern. The source-row graph opens on its first
verified match. Use the match controls to visit each occurrence, including
multiple matches in the same row. The source occurrence lists also offer
**Highlight this match**.

## Reading the graph

Gold nodes and orange links are the exact instances and selected relationships
in the chosen match. Gray nodes and links provide context from the same source
row. Select a node or link to inspect its source position and open its original
JSON. A repeated test ID can appear in multiple positions. Only the positions
belonging to the selected match are highlighted.

Complete subtrees follow selected nested edges. Partial paths, forks, and ordered
runs highlight only their matching edges. Matches are resolved using the
source-bound pattern indexes. The merged type network cannot establish a match.

Large rows use explicit graph pages. Matching links are prioritized on the
first page, followed by contextual links and isolated instances. A node may
appear on multiple pages. Very large matches can span pages. Use the row page
controls to inspect all relationships.

## Processing

The endpoint rechecks the source revision and selected rules. It currently
rebuilds the pattern index and source graph on each request. Memory and latency
measurement on large inputs remains STN-13 work. Parallel links can overlap
in the shared renderer.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

Tests cover repeated IDs, distinct matches within a row, each pattern kind,
large row paging and stale sources. CSV tests substitute the Shared snapshot
validator. Live browser acceptance requires the installed ML_Lab/PAH_Shared UI.
