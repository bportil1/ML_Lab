# UI-12F-02 — primary structural graph and candidate workbench

Baseline: ML_Lab-main(9).zip (2026-12-04), SHA-256
`506633e38600ccde4d6a5ea6a7669e32861cfb72c4904884aa9a8570595fbe7e`,
plus UI-12F-01. Shared renderer: PAH_Shared-main(3) plus UI-12A/C/D/E.
This is a standalone ML_Lab patch, not an edit of PAH's installed modules.
No remote source fetch, package downloads, or new dependencies.

## Integration and parity boundaries

- Primary structural graph: prefer `mountInteractiveGraphWorkbench`, preserve
  the underlying `viewer` object and `mlwb:source-open`, `mlwb:graph-select`,
  `mlwb:graph-viewport`, `mlwb:sandbox-overlay`, and `mlwb:source-focus`
  contracts. The original inspector, complete source record list and search,
  population switching, hierarchy navigation, and scientific analysis retain
  owner control. The seven legacy graphical navigation buttons hide only when
  the canonical toolbar exists; original JSON export and Close stay visible.
- Retain paged default and expose opt-in progressive viewport mode. Reapply
  hierarchy node decoration and emit viewport notifications on each batch.
  Display actual coverage and readiness, not the planned frame as completed.
- Source graph-only detachment is deliberately disabled: owner hierarchy CSS,
  scope highlights, HIA overlay and inspectors depend on the owner document.
  Keep existing HIA whole-workspace fullscreen and separate-window actions,
  with distinct labels. Graph-only fullscreen remains available in the
  shared toolbar. This is not full detached graph parity for the source view.
- Candidate sandbox: mount the same shared workbench over the owner-produced
  candidate graph, including graph-only detachment. Keep candidate selection
  linked to verified original IDs, with both original and candidate revision
  checks. Preserve explicit preview requests and pinned previous candidate
  behavior. Clear/destroy the workbench on source reset, settings invalidation
  and replacement, closing detached workbench resources through shared API.
  No new scientific calls for navigation/export or changes to source topology.
- HIA workspace visible SVG and HIA-11 SVG/PNG shortcuts use shared exporters
  if present. They retain their owner-specific filenames and actions. HIA-11
  refreshes its owner overlay before capture. Scientific overlay CSV, scope
  JSON, source JSON, and sandbox report JSON remain distinct owner exports.
  Shared complete supplied-graph exports use the canonical presentation
  records/layout and do not contain all owner-only DOM decorations or original
  scientific source records. Viewport graphics capture the current styled
  frame with explicit shared coverage metadata. Legacy APIs retain prior
  export behavior and navigation; fallback does not advertise new capabilities.
- Source/preview workbench teardown uses the workbench lifecycle, not merely
  `viewer.destroy()`. No installed package copies or private repo contents
  leave the working environment.

## Validation and local acceptance

Run both UI-12F controlled DOM suites against the actual standalone shared
renderer:

```bash
PAH_SHARED_GRAPH_MODULE=../PAH_Shared/src/pah_shared/static/interactive_graph_view.mjs node --test tests/test_ui12f_association_workbench.mjs tests/test_ui12f_structural_workbench.mjs
python -m pytest -q tests/test_hia11_visualization_contract.py tests/test_graph_asset_cache_revision.py
```

Controlled DOM tests exercise the actual controllers and shared renderer with
synthetic fixture payloads: primary mount, record selection, hierarchy node
attributes after progressive rendering, scientific metric overlay, candidate
selection linked to original, pinned candidate, no extra scientific fetches,
reset/lifecycle cleanup and basic shared API compatibility. The older API
fixture re-exports only the bare renderer; it is not a historical package test.
Python contract tests and JS syntax checks also run without Flask. These tests
are not native browser, scientific-estimator, or performance acceptance.

On the live checkout with refreshed local PAH_Shared, open a verified source
with population bindings; verify both paged and progressive navigation,
source record selection, actual hierarchy/metric coloring, HIA scope selection,
workspace popout/fullscreen, source JSON and current viewport SVG/PNG. Run
an explicit sandbox preview, verify candidate selection focuses original IDs,
check graph-only popup/return, and reset/close the source. Check graphical
export coverage and owner report contents separately. No actual native browser
or full Flask application acceptance was run in the isolated environment.

## Roadmap/ledger delta

- UI-12F-02: source implementation delivered; controlled DOM and contract
  tests passed; native browser/route acceptance pending.
- UI-12F-03: next, pyPIQUE classic/shared feature parity audit and repairs
  before changing defaults (edge labels/weights, edge visibility, inspection).
- UI-12F-04–08: unchanged; cross-consumer acceptance remains open.
- LT-01: full module/submodule synchronization remains deferred long-term.
  Canonical roadmap/ledger documents have not been modified.
