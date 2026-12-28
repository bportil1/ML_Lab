# STN-11 — Matrix and network selection synchronization

Choose a test-list column and build its dataset network. With **Sync matrix
and source network** enabled, selecting a cell in that column opens the
original source row's occurrence graph. Selecting a graph instance selects
its matrix cell. Use **Select in matrix** to explicitly scroll to the cell.
The source occurrence lists also offer **Open source row** and
**Select in matrix**. Aggregate test types can occur in many rows, so choose
a source occurrence before selecting a matrix cell.

## Source and working data

* Selections use the source revision, row ID and column ID. The row number
  is used only to locate the display page, and the row ID is checked before
  focusing a cell.
* The network always reads the original source. A working cell touched by a
  cell-edit operation is not automatically synchronized. The interface offers
  **Show original source row**. Undoing the edit restores automatic sync.
* A column excluded from the working layout must be selected in the matrix
  layout before it can be revealed. A busy matrix can require retrying.
* Synchronization does not edit the source, transformation recipe or layout.
  The shared workbench handles page changes and matrix selection.

## Implementation and verification

The host adapter uses the current shared matrix grid and pagination controls.
A source-bound endpoint builds the occurrence graph for the selected row.
Large rows retain the explicit graph pages introduced in STN-10. The adapter
checks the rendered row ID before focusing a cell.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn*.py' -v
node --test tests/test_stn11_selection_bridge.mjs
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

Python tests substitute the Shared snapshot validator. The JavaScript bridge
test uses a simulated shared grid. Live browser testing with the installed
PAH_Shared workbench remains necessary.
