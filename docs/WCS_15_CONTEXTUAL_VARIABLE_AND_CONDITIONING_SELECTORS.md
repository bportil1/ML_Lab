# WCS-15 — Contextual variable and conditioning selectors

Development baseline: WCS-14 in the standalone ML_Lab source repository. No change to the shared renderer or estimator definitions.

## Scope and operation map

| Existing operation | New selection mechanism |
|---|---|
| Structural level | Verified complete depth inventory |
| Atomic profile | Searchable observed columns; existing verified binding enforcement |
| Neighbor analysis | Adjacent mapped nodes, exact column choices and optional conditioner |
| Branch information | Members of the verified branch; optional context outside branch; add verified bindings in bulk |
| Level information | Members of the verified level; add verified bindings in bulk |
| Conditional level | Selected level / earlier levels / external target; add verified level or prior mappings |
| Factorization | Select prior parents per mapped level variable, explicitly commit the parent sets; independence assumption still explicit |
| Network accounting | Complete observed-node catalog, optional target, add all verified bindings |
| Structural sandbox | Select variable/group/target/retention fields; explicit verified-population binding-plan action or manual mapping for unverified sources |
| Empirical network | Complete variable and conditioning selectors |
| Linked population | Search within WCS-14's existing population-qualified selectors |
| Legacy descriptive, information, transform and comparison forms | Native exact single/multiple selections, including ordered grouping levels |
| Probabilistic model | Draft-variable selection; query variable and evidence-state choices from the explicit model JSON |
| Explicit discretization | Select the variable, method and bin count; optional JSON remains available for advanced interchange |

## Transport and integrity

Multi-select form fields are sent as repeated exact values, distinguished from legacy comma-separated strings by a `<field>__selection=1` marker. An empty marked selection is an empty tuple. Ordered grouping selections preserve DOM order and can be reordered without editing identifiers. Exact strings containing commas or long paths are not split or truncated. Old API form strings remain supported. Existing revision/generation and producer-binding checks remain authoritative. Search never changes selected observations or automatically runs a statistic. Bulk mapping is explicit; ambiguous mappings and reused variable/node identities are skipped, not inferred. Source and population changes discard stale graph choices; the sandbox and empirical-network controller ignore stale pending results after changes. Graph close/reset discards sandbox binding and graph-specific discretization drafts, which may be recreated or restored from explicit JSON. Cross-population policies from WCS-14 are unchanged.

## Scope limits and remaining work

The sandbox's fixed 100-ID / 256-character ID and 100-bin-definition transport limits have been removed. Its report inspector and changed-node chips are complete instead of capped previews; example-observation rows remain explicitly labelled examples. Existing estimator-specific restrictions (including allowed discretization modes and 2–128 bins) remain unchanged. Full selector catalogs and reports are in memory; browser virtualization is deferred. Explicit model specification and advanced binding-plan JSON remain supported; no automatic CPT or graph construction is introduced. Existing advanced panels remain until WCS-16. Legacy ordinary form actions still use page POSTs. Live mounted Flask/PAH acceptance is not established by the inline browser tests.

## Validation

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs15_contextual_selectors.py tests/test_graph_asset_cache_revision.py` from the standalone ML_Lab repository. The focused test exercises exact IDs (including commas and long paths), 10,003 choices, ordered repeated form values, rendered templates, branch/level/prior scope selection, duplicate prevention, explicit parent sets, source reset, guided binning and model evidence. Run the existing WCS-09–14, HIA, SU and structured-workbench regression suites as well. No source data or external services are required by the new tests. Browser tests require locally installed Playwright and Chromium and use rendered local HTML plus synthetic source events rather than mounted HTTP.
