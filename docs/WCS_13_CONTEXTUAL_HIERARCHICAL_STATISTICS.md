# WCS-13 — Contextual hierarchical statistics

## Workflow

Open a verified structured source (or a path-encoded table) in Structural Uncertainty, select an original node in the WCS-12 graph or its record navigator, and choose a contextual analysis action. Selection does not run estimators automatically. No manual node IDs or observed column mappings are necessary for the verified, unambiguous population binding case. The panel is collapsible under the existing WCS-05 mechanism.

The six actions reuse the existing HIA engines:

| Action | Original scope and estimator |
|---|---|
| Node statistics | Selected node's one verified observed column; HIA-04 |
| Direct neighbor information | Directly adjacent observed parents/children in the same population; HIA-05 |
| Branch statistics | Selected unique-parent branch including its root; HIA-06 |
| Same-level statistics | All eligible mapped nodes at the selected structural depth; HIA-07 |
| Level conditioned on earlier mapped levels | Joint prior vector of earlier-level mapped observations; HIA-08 |
| Population network statistics | All eligible mapped nodes in the current population, preserving original level inventory; HIA-10 |

Original structural members are retained, including nodes with no eligible bindings. Groups have no fabricated atomic entropy. Direct neighbors do not include siblings automatically. General cyclic and undirected graphs cannot use the existing HIA hierarchy estimators; DAG branch selection is unavailable. Multiple eligible columns for a node, or reuse of one variable across multiple nodes in the requested scope, are explicitly rejected as ambiguous instead of choosing one. Explicit advanced mapping controls remain available. No other population is pulled into a calculation.

## Scientific configuration and evidence

The contextual path uses the existing empirical discrete plug-in estimator, complete-case missing policy, preserved repeated values, no numeric binning, minimum complete-row support selected by the user (default two), and existing minimum joint-stratum support of two for conditional levels. Numeric summary/correlation measures are available only for actual numeric observations. Unbinned floats may make entropy/MI unavailable while numeric statistics remain valid. The existing advanced panels remain available for explicit binning, repeated-value handling, conditioning variable choices, target selection, and a separately declared factorization hypothesis. Conditioning on earlier levels is not an assumption of conditional independence. No changes to the underlying estimators.

Population occurrence records/default coverage are displayed separately from aligned value rows and complete-case support. Occurrence-only populations can have recorded occurrences but zero aligned value rows. No branch presence/count entropy or parent-child weighting is inferred here; WCS-14 owns cross-population information. Existing graphs and overlays remain untouched. Contextual JSON retains complete original scope membership, exact mappings, prior mappings, missingness, estimator settings, report provenance and support. Existing overlay controls still use their original advanced-report workflow.

## API and integrity

`POST /workbench/structured/hierarchy/contextual` uses the mounted URL with current `source_revision` and `generation` query pins and requires `X-ML-Lab-HIA: explicit-contextual-analysis` and JSON fields `source_revision`, `node_id`, `scope`, `min_samples`. The server resolves mappings from freshly verified source metadata. Client-provided mapping lists, unrecognized scopes, invalid node IDs, invalid minimum support and stale revisions are rejected. Unsupported/unmapped scopes return explicit contextual unavailability and a null report. Report status can itself indicate unavailable scientific estimates. The browser rejects late responses after selection, settings, or source changes and does not write or rerun on selection. JSON download is local. The existing opt-in verified-XML publication mechanism uses the original estimator report schema and records resolved contextual configuration; unavailable null reports are not published.

## Validation

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs13_contextual_hia.py tests/test_graph_asset_cache_revision.py`. The browser fixture uses a local Chromium executable and the PAH_Shared renderer from its installed package or the `WCS12_SHARED_VIEWER` path, with simulated HTTP responses. Mounted Flask and PAH acceptance must still be run in the user's environment. No PAH_Shared changes or new runtime dependencies; no arbitrary operation size ceilings. The complete reports and tables are currently in memory; large result rendering is not virtualized.
