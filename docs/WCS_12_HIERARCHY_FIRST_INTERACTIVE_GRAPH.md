# WCS-12 — Hierarchy-first interactive graph

## Scope and ownership

This patch builds on WCS-11 and uses the already-installed PAH_Shared SU-02 + GRAPH-SCALE-01 interactive graph engine. No renderer fork or additional PAH_Shared patch is needed. ML_Lab owns its source interpretation, population projection and display context; PAH_Shared owns SVG drawing, selection, camera, paging and navigation. All routes remain project-local and revision/generation-pinned. No analysis, publication or model training is automatically invoked by opening the graph.

## Presentation and layout

- The source graph on Structural Uncertainty → Data opens automatically after the page has loaded if a verified source is selected, the shared asset is available, and the graph panel is not collapsed. Existing popout opening behavior remains. Open / reload and Close remain explicit controls. Advanced source selection, publication details and population inventory start collapsed for a selected source, respecting the user's saved fold preferences.
- For a validated tree or forest, the adapter supplies `recorded` positions to PAH_Shared. Roots and sibling subtrees are deterministically ordered (declared ordinal first, then label and ID). Leaves receive disjoint horizontal slots; each internal node is centered across its direct children. The implementation uses iterative postorder, retaining exact depth groups. DAGs keep the existing layered layout and general graphs keep the circular layout. No containment edges are introduced or removed, and topology/observation records are unchanged.
- Every original graph node and edge is retained in the complete graph payload. Large graphs retain the shared overview, paging and full-record search. Recorded coordinates are display positions, not statistical or causal layers. No new graph size limits have been added.

## Display context and bindings

The graph response now includes an owner-controlled `hierarchy_context` object (`ml-lab.hierarchy-display-context@1`) outside the unchanged `pah-shared.graph-view@1` renderer contract. This describes exact source levels (where defined), source edge incidence, explicitly declared population anchors, declared variable bindings, and the direct eligible bindings for the current population. Population summaries additionally expose the observation unit and explicit variable-to-node mappings. Multi-node or merged bindings are shown as non-atomic context, never promoted to an eligible single-node analysis. Unknown mappings are not inferred from labels, parent-child edges, or path prefixes.

The graph uses a pale-blue fill for a binding in the selected population/current table; a pale-violet fill for another population or a non-atomic declared binding; and a neutral fill otherwise. Dashed outlines mark population anchors. A population anchor indicates the declared observation scope, not membership of every descendant. The legend and accessible node labels explain these states. Explicit HIA-11 measured overlays may replace fills; anchor outlines remain. No metric overlay is produced by structural inspection.

Flat delimited and explicitly legacy table-only adapters expose their actual column-node mappings as exact table bindings. These adapters already construct each column node from the physical header. Arbitrary imported StructuredObjects and general graph adapters do not acquire guessed mappings. Header-encoded CSV and verified XML publication bindings retain their previous priority. Explicit StructuredObject byte-pinned requests now reject changed bytes before parsing the replacement document.

## Interaction

- Select an original node to inspect its label, full ID, source kind, structural level, incoming/outgoing incidence, declared bindings, anchors, related population record counts and default coverage. Select an edge to inspect the actual endpoints. Group summaries are never marked as original nodes.
- The record selector is immediately below the graph. Search matches exact source IDs, labels, endpoints, population IDs and declared variable names. Optional population filtering changes only the record list, never the graph, dataset or analytical scope. Paged lists still expose the complete record catalog.
- A selected node with another declared population exposes an explicit `Analyze <population>` action. This submits the existing generation/revision-pinned WCS-11 population form; it is a scoped page operation, not an automatic join or in-place population swap. After the page reload, the graph automatically opens using the new projection. Existing population inventory and manual controls are preserved.
- Fullscreen, new-window, scope inspection, HIA metric overlays and visible SVG export are retained. The graph-level `Export complete source JSON` action does not depend on a successful HIA overview response. It exports the complete graph response (original records, view, context and binding/population metadata), not only the current page. The existing HIA complete-graph export retains its original fields and includes the new context. The raw source inspector no longer truncates at 8,000 characters.

## Validation

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs12_hierarchy_first.py`. For the real renderer browser fixture, install the standalone PAH_Shared package in the active local environment, or set `WCS12_SHARED_VIEWER` to the local `interactive_graph_view.mjs` file. The Chromium fixture imports the actual renderer from an inline Blob URL and simulates only the local HTTP payload and explicit form submission; no network server or external service is needed. Tests cover deterministic branch positions, deep trees, forests, explicit population and merged binding context, verified XML projection, flat/path table mapping, absence of inferred manual mappings, graph roles, search, selection, zoom, and exhaustive export.

Live Flask/PAH acceptance remains separate: open a verified WCS-10/11 publication, verify the default hierarchy, select a child population through the graph, confirm the new revision and mappings, run explicitly selected HIA metrics and inspect full-screen/new-window/SVG export. Re-open a flat and a path-encoded CSV, and verify both retain their intended topologies. Inspect a large paged graph and confirm the complete export covers all source records. No original data should change.

## Boundaries / follow-up

WCS-12 does not introduce cross-population estimators, infer branch-wide population membership, change measured HIA estimators, or replace the existing Option A/B/C sections. WCS-13 will integrate contextual scientific analysis; WCS-14 handles cross-population information; WCS-15 handles variable and conditioning selectors; WCS-16 consolidates redundant scientific panels. Existing shared display-page budgets, full-memory graph payload and repeated source verification remain; graph chunk loading and virtualization are still deferred. Graph selection can be reset by an explicit population change/reload. Full mounted-browser acceptance is outstanding.
