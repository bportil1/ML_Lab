# WCS-14 — Cross-population hierarchical information

## Scope and use

Apply after WCS-13 in the standalone ML_Lab repository. No PAH_Shared change is required. Open a verified WCS-10+ XML collection, related-delimited-table descriptor, or canonical hierarchical dataset. In Structural Uncertainty → Data → Original structure, open **Linked population information**. Select an ancestor and a descendant (which may be several population levels away), the mode, and variables from the displayed population-qualified bindings. Select **Compute linked information**; nothing is computed by selecting a source or graph node alone. Export the complete JSON report as needed.

The panel works even without the shared graph renderer. The previous single-population HIA and Feature Profiling estimators are unchanged. Older XML manifests without relational evidence cannot use this inspector until regenerated. Explicitly declared external tables normally have unknown occurrence coverage.

## Estimands

The sampling frame is the recorded ancestor occurrences, not the original source graph's nodes. Follow only declared immediate-parent record keys on one ancestry path. No row-order matching, sibling Cartesian products, inferred independence, aggregation or imputation. The three modes are:

- `occurrence`: for each ancestor, count all linked descendant occurrences. A count is exact only if every reachable parent-to-child link on that path has complete coverage. A complete link with zero children proves that branch has no descendants further down the selected path. Unknown and missing coverage remain distinct in diagnostics and exclude the ancestor from exact-count estimates. Compute frequency distributions and empirical H(N) and H(1[N>0]). Optional ancestor variable vector X yields H(N|X), I(N;X), H(presence|X), and I(presence;X), on the matched cohort (which may be smaller than the unconditional count cohort).
- `ancestor_descendant`: X is a nonempty vector of ancestor variables, Y a nonempty vector of descendant variables. Compute H(X), H(Y), H(X,Y), H(Y|X), I(X;Y). Optional Z is the joint vector of explicitly selected variables on the path, including intermediate populations. Compute H(Y|Z), H(Y|X,Z), I(X;Y|Z). Without Z, CMI equals MI.
- `descendant_dependence`: both X and Y are disjoint, nonempty variable vectors from the same descendant record. Conditioning Z can include ancestor, intermediate or remaining descendant variables. This measures conditional dependence of aligned descendant values, not different sibling populations.

All variable references are `{population_id, variable_id}` and require an exact declared single-node binding. The three vectors must be disjoint. Distinct siblings cannot be analyzed together by this contract: a separately verified record alignment is needed, and a sibling alignment importer is not implemented here.

## Explicit weighting and complete cases

Occurrence mode uses one equal-weight row per recorded ancestor with exact counts. Value modes require a visible weighting choice:

- `descendant_equal`: every eligible linked descendant occurrence receives equal weight. Ancestors with many eligible descendants contribute proportionally more.
- `ancestor_equal`: each ancestor represented by at least one eligible descendant receives equal total mass. If ancestor a has m_a eligible descendant records after complete-case filtering, each gets mass 1/m_a, normalized across represented ancestors. This is the empirical distribution from choosing a represented ancestor uniformly and then choosing one of its eligible descendant records uniformly. It is not an estimate of the unconditional distribution over all ancestors.

Verified zero-child ancestors count in occurrence analysis but contribute no child-value row. Unknown coverage may still contain observed value rows; the value estimand describes observed linked complete cases only. Incomplete coverage is explicitly reported; no correction for unobserved records is attempted. Parent-weighted estimation requires both the specified minimum number of complete linked rows and the minimum number of represented ancestor units; descendant-weighted estimation checks the minimum complete linked rows and reports the number of represented ancestors. These are eligibility thresholds, not effective sample-size or inference guarantees.

All joint and marginal probabilities for an information report use exactly the same weighted complete-case cohort. Cells with explicit null, missing, unknown or unresolved multiple states are excluded, with counts per candidate linked row. Empty strings are separate categories. Boolean, integer and string values remain distinct. Floating-point and non-scalar values are rejected rather than silently discretized. The existing discrete HIA scalar encoding is reused. The weighted empirical plug-in estimator uses log base 2. Conditioning strata (including singleton strata) are reported without significance claims, smoothing or arbitrary binning. No conditional independence is asserted.

## API example

```python
from ml_lab.structured import analyze_cross_population
report = analyze_cross_population(
    dataset, ancestor='systems', descendant='events',
    mode='ancestor_descendant', weighting='ancestor_equal',
    left=[{'population_id':'systems', 'variable_id':'type'}],
    right=[{'population_id':'events', 'variable_id':'status'}],
    conditioning=[{'population_id':'measurements', 'variable_id':'quantity'}],
    min_samples=2,
)
```

The read-only JSON endpoint `/workbench/structured/hierarchy/cross-population` requires `X-ML-Lab-HIA: explicit-cross-population`, the selected source revision and canonical dataset digest, explicit mode and policy, and exact variable lists. It reloads the existing verified selection and related source bytes before analysis, then checks the selection and source again before returning. The response records source path, selected projection digest/revision, configuration, full logical dataset digest, resolved mappings, ancestry, weights, coverage and per-ancestor support. The controller ignores late responses after configuration changes. No files are written by this endpoint. The existing immutable HIA publication schema is restricted to a single-population projection and binding digest; this new report is intentionally downloadable only, not misrepresented as a single-population publication.

## Analytical fixture

Three recorded descendants of A have Y=A; one descendant of B has Y=B. C has verified zero descendants; D has unknown coverage. With X identifying A/B among eligible value rows, equal-ancestor MI = 1 bit; equal-descendant MI = H(3/4,1/4) = 0.811278 bits. Both have H(Y|X)=0. Count support includes A=3, B=1, C=0, excludes D; H(N)=log2(3). A multi-level fixture marks one intermediate link unknown and checks that the ancestor count remains unknown despite observed descendants. An XOR fixture verifies marginal MI=0, conditioned MI=1 bit with equal ancestor weights.

## Validation and limits

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs14_cross_population.py tests/test_graph_asset_cache_revision.py`. Includes known weighting-specific results, missingness and complete-case reweighting, explicit coverage, multi-level paths, XOR conditioning, 1,201 populations, 10,001 descendants, invalid sibling paths, tamper rejection and actual Chromium controller interactions with simulated HTTP responses. Mounted Flask and PAH-hosted checks require the target local environment. No new fixed operation-size limits; dataset, indexes, candidate rows and reports are in memory. Numeric binning and explicit sibling alignment are not part of this patch. WCS-15 will address broader contextual variable/level selectors in the existing inspectors; WCS-16 will consolidate the redundant interface panels.
