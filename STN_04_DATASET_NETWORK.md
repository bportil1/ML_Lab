# STN-04 — Combined dataset network

Select a source column in **Embedded test records**, choose the relationship
rules, and select **Build dataset network**. The network browser shows
components, test types and directed edges. Select an edge to inspect its
actual source occurrences and their attributes.

## Network semantics

The network contains every identified test type in the selected column,
including types with no selected relationships. Edges aggregate the
occurrence-level relationships selected in STN-03. Direction, relationship
kind and field remain distinct. Self-loops and disconnected components are
retained. Components use weak connectivity.

A type-level path can combine edges from different source records. The
network does not assert that such a path occurred in any one record.
Use edge occurrence tracing for the original source evidence. Sequence and
subtree matching against actual occurrences remain STN-06 and STN-07 work.

Each type and edge reports occurrence and distinct-record counts. Source
diagnostics and unidentified occurrences are reported. Unidentified objects
cannot be type nodes or edge endpoints.

## Implementation and limits

`build_dataset_test_network` produces the combined network and component
membership. `network_page` provides paged component, node, edge and
edge-occurrence views. The graph identity binds the source revision, column
and selected rules. Every HTTP request revalidates the source.

The current browser presents the network as navigable lists. The interactive
graph visualization and frequency encodings are planned for STN-09. The
network is rebuilt for each request and the matrix reader loads the full
source. STN-13 will measure large-input memory and latency. Selection state
is not yet published to the Artifact Workbench.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

The tests use the CSV owner reader with the Shared snapshot validator
substituted. Browser acceptance requires the installed ML_Lab/PAH_Shared UI.
