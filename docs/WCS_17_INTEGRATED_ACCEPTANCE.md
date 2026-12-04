# WCS-17 — Integrated acceptance and scale continuity

Baseline: standalone ML_Lab through WCS-16; PAH_Shared through WCS-07 (including the earlier graph infrastructure and scale changes). This is the final **scheduled implementation patch**, not a certification of the user's deployed PAH runtime.

## Delivered changes

- Cross-phase tests exercise real local publications, profiling, original topology, population-specific bindings, linked occurrence analysis, HIA analysis publication/reopening, instance isolation, companion tampering, and unchanged source bytes. Both regular CSV and checkpointed TSV producers are exercised, with exploded and nested repeated branches respectively.
- Ordinary flat and path-encoded tables are checked through both profiling and information estimators. Raw XML and nested JSON topology remain distinct from aligned observation records. Explicit external related-table intake preserves unknown coverage rather than manufacturing zero counts.
- HIA, sandbox, association, cross-population, and legacy synchronous analysis routes recheck the current instance, generation, selection and source revision after computation, before returning a result or requesting an HIA publication. A rejected legacy form clears its computed result. This is an optimistic revision check, not a transaction spanning an estimator, source files and a browser tab; a subsequent change can still make a previously returned report historical.
- Typed XML preview record counts now have an explicit user-selected positive integer budget, with no fixed upper ceiling of 10 (HTTP) or 200 (engine/snapshot). The default per-value node ceiling (10,000 in the engine / 2,000 in HTTP) is removed. Explicit caller-selected per-value budgets still reject over-budget values. The complete typed materialization path continues to ignore the preview count; existing artifact schemas remain intact.
- Representation scatter coordinates now cover every fitted row, instead of an automatically sampled 240 points. The original `sampled` and `total_rows` fields remain available. Empirical association graph labels retain complete variable names; the shared renderer can visually abbreviate labels without changing their source identity.
- Existing XML parser security, source containment, cryptographic verification, input types, scientific eligibility, and explicitly requested budgets are retained. No dependency or new storage engine is introduced.

## Running the integrated tests locally

From the standalone ML_Lab repository, with the environment that actually runs the application activated:

```bash
PYTHONPATH=src python -m pytest -q tests/test_wcs17_integrated_acceptance.py
```

Cumulative regression suite (uses optional installed packages if available; inspect each skip):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q -rs \
    tests/test_wcs*.py tests/test_iaw*.py tests/test_hia*.py \
    tests/test_su0*.py tests/test_su1*.py tests/test_xml_collection*.py \
    tests/test_xml_typed*.py tests/test_structured*.py \
    tests/test_graph_asset_cache_revision.py
```

Real HTTP and Chromium acceptance is opt-in. It requires locally installed Flask, Playwright, Chromium and updated PAH_Shared. Do not download packages or browsers during a private acceptance run. The test creates synthetic XML input and an isolated temporary project, binds only loopback, blocks browser requests to other origins, and exercises standalone and non-root mounted-prefix blueprints without simulated HTTP responses. These tests are not a full PAH-host application test.

```bash
WCS17_BROWSER=1 PYTHONPATH=src python -m pytest -q -rs tests/test_wcs17_live_browser.py
```

If Chromium is not on PATH, set `WCS17_CHROMIUM` to its existing local executable. A skipped live test is not a pass. Run the existing SU-11 live browser test separately if desired.

## Live acceptance gates (user's actual standalone and PAH environments)

Use a disposable local project and copies of original sources. Do not overwrite research publications just for acceptance. Verify both C5 and C7 when appropriate.

| Gate | Required live check |
|---|---|
| A — Data continuity | Open XML Data, select heterogeneous compatible sources, compare, configure a recipe, select all eligible predictors, validate, preview and export. Confirm intermediate operations remain in place, failed operations retain inputs, explicit export is the only write, and the generated table activates automatically. Switch Data → Feature Profiling → Structural Uncertainty without retyping a path; verify collapse/reopen, browser history and instance isolation. |
| B — Profiling and shared matrices | Select feature and pair, change metric/filter without resetting other selections, export complete results; use long paths and both light/dark appearance. Scroll both axes and confirm sticky headers, readable values, and distinct unavailable vs zero. |
| C — Hierarchical data | Regenerate a WCS-10 collection with separate children and grandchildren, singleton/absent branches, nested values and exploded parent output. Reopen main publication, verify original record and child counts, and test ordinary flat CSV, path CSV, raw XML, nested JSON, explicit related CSV/TSV descriptor and an older IAW publication. Confirm an altered companion is rejected. |
| D — Scientific interaction | Select graph nodes, including grouping and foreign-population nodes, open the indicated population, run individual/neighbor/branch/level/network and linked occurrence/value estimates, switch weighting policies, choose conditioning from the catalog, and inspect complete reports. Verify zero/unknown distinction and no invented grouping entropy. Test optional association view, matrix, report exports, and explicit probabilistic graphs under General ML Tools. |
| E — Integrated acceptance | Reopen a saved child-population HIA publication, verify its lineage and unchanged inputs, switch datasets during an analysis, confirm stale requests are rejected, test a second instance/project, and repeat the workflow in actual PAH-hosted ML_Lab. Record software versions, local revision, environment, dataset dimensions, timings, failures and skips. |

## Remaining limitations and scope boundaries

- Actual PAH-host acceptance, real HTTP/browser tests and mounted Flask routes require the user's runtime. Offline tests and inline Chromium fixtures do not establish those gates as passed.
- The external-table relationship descriptor has no graphical key-mapping editor. Keep nested arrays preserve evidence but are not automatically expanded into separately analyzable populations. Mixed nested reductions beneath separated populations remain limited. Regenerate legacy collections for verified modern relationships.
- Linked population reports are complete downloadable JSON, not a separate content-addressed cross-population publication schema. Sibling populations require explicit verified alignment before value analysis. Continuous cross-population estimates still require explicit discretization; no independent-sampling or significance claim is made.
- Advanced synchronous form navigation and population switches still reload a scoped page; the consolidated interface is not a full single-page application. Session collapse preferences and draft state do not constitute a permanent project workflow record.
- Repeated verification and complete in-memory datasets, plots, matrices, selectors and graph payloads may be expensive. The extra revision check is intentional and may add latency. Deferred backend optimization must preserve revision identity and statistical scope.
- The global arbitrary-limit audit remains incomplete. Remaining examples to review: legacy XML extraction preview controls, typed preview record-root candidate presentation, autoencoder history presentation, sandbox example display, and older generic data previews. Some are labeled previews or explicit budgets, not scientific computation ceilings; audit their paths before changing semantics. Shared graph pages bound one rendering frame, not total analytical coverage. No fixed point-count cap replaces the removed representation scatter cap.
- Deferred: PAH_Shared reusable viewport/chunk loading and matrix virtualization; backend/database optimization after live acceptance; general HSQA_DBN tooling migration only when separately requested. See `ML_LAB_FUTURE_TODOS.md` for open work; WCS-01–17 documents record implementation history separately.
