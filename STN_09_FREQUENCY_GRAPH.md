# STN-09 — Frequency graph

Build the dataset network after choosing relationship rules. The graph opens
first. Select a type or directed edge to see its occurrence and source-row
counts. Types link to attribute profiles and edges link to source occurrences.
**Network lists** remains available for inspecting parallel relationships.

## Display

* Node shading and edge width encode frequency. Switch between occurrence
  count and distinct source-row count. Each scale uses the maximum for that
  metric across the entire network, separately for nodes and edges. The
  visual scale uses the square root of the count divided by the maximum.
* The layout uses directed traversal tiers for display. Disconnected
  components and cycles are retained. Layout position does not establish
  an execution order or a source-observed path.
* Small networks are displayed together. Above the shared renderer's drawing
  capacity, the view provides explicit pages. Each edge occurs on one page,
  with its endpoints; isolated types have their own pages. A type may appear
  on multiple pages. Page controls allow direct navigation. Counts and scales
  remain network-wide.
* The shared renderer draws parallel links on the same route, so they may
  overlap. Use the edge list to select each relationship independently.

## Processing

The source revision and relationship rules are checked on each request.
The graph projection is read-only and uses PAH_Shared's interactive graph
renderer. The network is rebuilt for each page request. Large-input memory
and latency measurement remains STN-13 work. Selecting and highlighting
actual matching subtrees remains STN-10 work.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

Tests cover exhaustive and paged projections, source binding, frequencies,
cycles and isolated types. The CSV tests substitute the Shared snapshot
validator. Live browser acceptance requires the installed ML_Lab/PAH_Shared UI.
