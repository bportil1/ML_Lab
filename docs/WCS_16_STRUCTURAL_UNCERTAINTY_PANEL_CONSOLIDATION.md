# WCS-16 — Structural Uncertainty panel consolidation

## Intent

Make original source structure the principal workbench, remove duplicate Option A/B and empirical graph pages, and keep every distinct scientific operation and explicit model workflow. The existing structured POST action/section pairs, source revision pins, population selection, publication routes and analysis APIs are unchanged. The legacy `?section=profiling` URL renders the same hierarchy-first workbench; it opens the advanced panel by default (subject to saved preferences). The top-level Feature Profiling tool remains separate.

## Capability relocation checklist

| Previous surface | New surface | Preserved behavior |
| --- | --- | --- |
| Data source structure | Primary original hierarchy | Exact source topology, graph export, selection, context and population anchors |
| Hierarchy navigator and HIA-04–11 | Contextual inspector plus individually collapsible advanced inspectors | All explicit mapping, estimator, support, factorization, overlay and publication controls |
| Option A topology report | Advanced scientific controls | Existing `data/structure` and `profiling/structure` operations; one visible form |
| Option A observation report | Advanced scientific controls | Missingness and numeric descriptors for explicitly selected variables; ordinary table profiling remains in Feature Profiling |
| Option A nested variance | Advanced scientific controls | Ordered group variables and existing decomposition |
| Option B entropy, conditional entropy, MI, CMI | Advanced scientific controls | Exact variable selectors, explicit bins, missingness and support settings, existing JSON report endpoint |
| Whole-network information page | Information matrix below original hierarchy | Every requested pair, diagonal entropy, per-pair evidence, full-joint entropy and total correlation on the estimator's matched cohort, JSON export |
| Empirical network graph | Optional association view inside matrix results | Existing renderer, threshold, selection, fit and overview; closed by default, lazy mounting on open |
| WCS-14 linked population analysis | Linked population information | Explicit coverage, alignment, weighting and conditional analysis |
| SU-10 candidate sandbox | Collapsible advanced sandbox | Existing evidence, candidate preview, matched utility and export |
| Structured transformations | Representation context | Full, depth, subtree, aggregate and flat transformations, JSON artifact export |
| Matched structural comparison | Comparison context | Same matched holdout and comparison report |
| Option C | General ML Tools → Models → Explicit probabilistic graphs | Independent drafts, model validation, parameter fitting, exact query and explicit fit/query; same route and source selection |

All returned scientific report JSON is rendered without the inherited 120,000-character display truncation. The common result panel now downloads the already-computed report directly; it does not rerun the submitted analysis. Existing server-generated report/artifact downloads remain available. The separate association renderer is optional: it is not required to calculate, inspect or export the complete matrix. Matrix MI/CMI values are not sufficient to reconstruct arbitrary higher-order joint dependence; the existing separately estimated joint report is retained. Source links are not empirical or probabilistic edges.

## Compatibility and limitations

- No new dependency, processing ceiling, estimator or schema was introduced. No modifications to PAH_Shared are necessary.
- Data and legacy structured profiling URLs share the presentation; scientific POSTs still use their original section/action pairs. Sidebar selection is normalized to Data for those URLs. Other workbench sections remain accessible through their existing primary navigation.
- Saved collapse preferences still take precedence. Advanced graph panels are folded by default, not deleted. The matrix view renders first, and the graph disclosure can be expanded without another scientific request. With PAH_Shared unavailable, original topology reports and the matrix remain accessible, but existing graph-dependent HIA interactions are unavailable.
- Advanced synchronous form submissions still reload the page and can discard ephemeral results from other inspectors. WCS-16 is not a new SPA/router. Existing publication and download options should be used to retain reports across navigation.
- Full reports, matrix cells and selector catalogs remain in memory. Shared virtualization and backend optimizations remain deferred.
- Live mounted Flask and PAH-hosted acceptance remain outstanding. Inline Chromium fixtures exercise the actual association renderer with local simulated responses, not a mounted server.

## Validation

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs16_panel_consolidation.py` in the standalone ML_Lab checkout. Regressions: WCS-05, 07, 12–15; structured whole-network, ML-UW-36, graph asset cache revision, SU-11 acceptance. WCS-16 tests cover both old URLs, all retained form actions, separate model/representation/comparison context, no-renderer fallback, lazy actual association renderer, complete matrix and exact report exports without recomputation. Opt-in mounted tests require existing local Flask/browser dependencies. No package downloads are needed for the patch itself.
