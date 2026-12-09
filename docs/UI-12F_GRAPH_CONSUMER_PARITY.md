# UI-12F — graph consumer parity and first integration

Date: 2026-12-08 (America/Denver). Delivery, not live acceptance.

## Source evidence

Standalone archive snapshots retrieved from existing user uploads (December 4), not live checkout. No repository/network operations outside the isolated working copy. The shared baseline is PAH_Shared-main(3) plus UI-12A/C/D/E. The four consumer archives are:

| Archive | SHA-256 |
|---|---|
| ML_Lab-main(9).zip | 506633e38600ccde4d6a5ea6a7669e32861cfb72c4904884aa9a8570595fbe7e |
| pyPIQUE-main(7).zip | de8277ac53f72ecce863284a60d958436fe4f784c37db2c387225d5d5633bf17 |
| Code_Repository_Cataloguer-main(4).zip | 0e45475f4fd6f6e6e16f2869119d1ee79cdf45fa0ce19d610397446912c94281 |
| HSQA_DBN-refactor(10).zip | 899c5c0270aaa440b1a33bcedacb92bc4be6a95540f7cecee063a9b0d7fbd781 |

## Source-level parity inventory (not an exhaustive UX acceptance)

| Consumer | Evidence | Migration decision / gate |
|---|---|---|
| ML_Lab empirical association graph | `src/ml_lab/ui/static/ml_lab_structured_network.js`, `src/ml_lab/ui/structured_network_view.py`, `tests/test_wcs16_panel_consolidation.py` | Migrate existing graph-view@1 consumer to canonical workbench now. Preserve threshold and full report, undirected non-traceable association semantics, matrix selection and source revision. |
| ML_Lab primary structure | `src/ml_lab/ui/static/ml_lab_structured_graph.js` | Later: preserve source fingerprint, `mlwb:source-open`, `mlwb:graph-select`, viewport decoration, cross-population filters, HIA popout and `mlwb:sandbox-overlay` behavior before consolidating existing toolbar. |
| ML_Lab sandbox | `src/ml_lab/ui/static/ml_lab_structured_sandbox.js` | Later: preserve detached candidate view, original source and owner calculations. |
| pyPIQUE | `src/pique_py/static/shared_graph_bridge.js`, `model_explorer.js`, `visualizer.js` | Existing opt-in shared adapter; Classic remains default. `showAllEdges` is a no-op in shared adapter, inline edge weights remain Classic-only, edge inspector uses original edge index. Audit original edge styling, direction, model modes and inspector callbacks before any default switch. |
| Code Analyzer | `code_analyzer/shared_call_graph_pilot.py` | Old graph@1 read-only pilot with 2,000-node/10,000-edge resource limits and explicit coordinates; original network retains AST evidence. Need graph-view@1 adapter and evidence/identity acceptance, not just removal of limits from old contract. |
| HSQA_DBN | `utils/visualization/app.py`, `mi_figure.py`, `cmi_view.py`, `network_state.py` | Dash/Plotly stack. Keep owner-specific MI/CMI and campaign/result selection; require an explicit bridge and export/interaction parity. No automatic replacement. |

## UI-12F first integration

The optional empirical association graph remains lazy: only opening it (or restoring its existing disclosure preference) mounts the viewer. With a UI-12E-compatible package, use the installed `mountInteractiveGraphWorkbench`, retain its underlying viewer for owner updates and matrix selection, and opt into the progressive-viewport toggle while retaining the paged default. Use its built-in navigation/export/fullscreen/new-window controls. Hide the two duplicated owner navigation buttons (Fit/Overview) only for the new workbench. Keep owner Clear selection and full report JSON operations. Older packages with the basic shared API retain Fit/Overview and display a clear upgrade message. No new vendored renderer, no new dependency downloads.

The threshold applies only to the supplied graph. Its total measured association counts remain in coverage; unmeasured pairs remain in the matrix/report. Graph exports are presentation artifacts, not complete scientific reports. Invalid threshold inputs no longer make matrix selection or Clear selection apply a different invalid filter: the last successfully displayed view is authoritative. Existing source revision checks remain unchanged. Changing analysis settings destroys the workbench (including detached window/export lifecycle); collapsing the association panel returns a detached view to its owner. A filtered association is never promoted to a causal or traceable edge.

Native fullscreen/detach/export appearance and browser behavior require local acceptance. Detached graph selection continues to update the owner inspector, which stays in the owner page; it is not copied into the detached graph window. This is a deliberate ownership boundary, not feature parity for every possible popout. No new scientific computations, changes to report schemas, or automatic analysis calls are introduced. No other modules are modified.

## Validation

`PAH_SHARED_GRAPH_MODULE=../PAH_Shared/src/pah_shared/static/interactive_graph_view.mjs node --test tests/test_ui12f_association_workbench.mjs` runs the actual shared renderer and controller with controlled DOM fixtures, verifying lazy mounting, filtered graph/matrix selection, invalid threshold handling, workbench cleanup, lack of extra compute calls, and explicit basic-API compatibility. Node syntax check also passed. Existing WCS16 native-browser acceptance is extended for shared workbench controls; Flask is absent in the isolated environment, so full ML_Lab routes/scientific tests and browser acceptance remain unexecuted here. Do not infer benchmark performance or certified live acceptance from controlled DOM tests.

## Roadmap delta

- Completed delivery: UI-12F-01 source-level inventory and ML_Lab empirical association workbench integration.
- Pending: native acceptance, primary structural graph + sandbox integration, pyPIQUE parity, Code Analyzer graph-view@1 evidence migration, HSQA_DBN Dash integration feasibility.
- Proposed next: UI-12F-02 primary structure/sandbox parity, provided the live standalone baseline matches. Avoid extending the shared graph indefinitely before consumer validation.
- LT-01 remains deferred: full ecosystem synchronization of appropriate underlying objects with canonical ownership and domain-specific boundaries. This patch is not a full module/submodule synchronization.

The canonical Universal Roadmap and ledger are not overwritten by this delta.
