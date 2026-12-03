# WCS-06 — Consolidated Feature Profiling

## Scope and user workflow

Built on WCS-05. The verified active workbench dataset remains authoritative; no
new source registry, modeling engine or database schema is introduced. Run or
recompute the profile explicitly, then inspect a feature by selecting its name
in the statistics table. Its contextual inspector shows descriptive statistics
and a histogram or frequency distribution according to the existing display
role. Select an off-diagonal matrix cell to inspect the pair, including all
existing A2 estimates and a type-appropriate scatter/group/frequency view. An
unavailable estimate is shown as a dash, distinct from numeric zero. No separate
single-feature or pairwise setup form is needed. Existing display-role editing
is retained. Identifier/excluded roles do not imply an appropriate distribution;
the source descriptive statistics remain available.

Metric switching, feature selection, pair selection and named matrix filtering
update in place. The initial explicit profile computation and display-role
updates still use the normal page route. The new read-only JSON inspection
request is pinned to the active instance, generation, experiment revision,
source checksum and display-role cache identity. Late responses are ignored;
errors retain prior results. Existing full-page link/form fallback is retained.

## Scientific coverage and scalability

- A2 relationship eligibility and estimators are unchanged. Candidate columns
  are nonconstant, non-identifier inferred integer/float/boolean/categorical
  fields with at least three non-missing values. The default matrix now includes
  every such column, even if pairwise overlap is insufficient for an estimate.
- Matrix filtering hides selected named axes only; it does not subset rows,
  change estimator settings, recompute metrics or affect the complete export.
  Colors are still relative to the full matrix peak for the displayed metric.
- A2 MI is in nats (scikit-learn), NMI and correlation coefficients are unitless.
  A2 pair support counts nonmissing rows before estimator-specific conversion;
  contextual plot support may differ after numeric conversion. No independence
  or causal relationship is inferred. Numeric MI discretization is unchanged.
- Frequency distributions retain every observed category; histograms aggregate
  all valid numeric observations and include numerical bin edges in JSON.
  Scatter geometry includes every complete numeric pair; group summaries
  include every observed category. Categorical pair results use
  `encoding: sparse_nonzero@1`, `x_categories`, `y_categories`, and `entries`
  (`left`, `right`, `count`) rather than the former capped dense `rows` preview.
  Absent combinations of observed categories are exact zeros. External JSON
  consumers of the previous contingency `rows` field must adapt. No in-repo
  consumer other than the revised template and tests was found.
- The complete JSON export contains all A2 relationship records, the full
  matrix for the chosen metric, feature summaries and the currently selected
  contextual inspections. It is not a raw dataset export or an export of every
  possible scatter plot. The legacy GET JSON endpoint still accepts an explicit
  caller-selected `matrix_limit`; the workbench and its complete export do not.
- Cache namespace bumped to avoid reusing former capped view records. The
  existing project-local optional cache still evicts old view entries; eviction
  does not restrict calculation or export. Derived complete view geometry can
  increase cache and response size. No forced sampling or new data-admission
  ceiling was introduced. Explicit caller `max_rows` sampling remains supported
  for compatibility. Browser DOM, memory, quadratic pairwise computation and
  host HTTP limits remain real constraints; shared virtualization/chunking is
  a separate initiative, not an arbitrary restriction on scientific scope.

## Acceptance

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs06_feature_profiling.py`.
Also run the existing UW-04, UW-05, UW-13 and WCS-05 regressions. In a live
standalone and PAH-mounted instance, load a verified dataset, compute the
profile, inspect a feature, change the matrix subset and metric, inspect a
pair, export complete JSON and change the active dataset from another tab.
Confirm the old view rejects further pinned requests and preserves visible
results with an error. Confirm role changes and filters remain interpretable.
The Chromium fixture exercises actual rendered templates and browser JS with
simulated HTTP responses; the mounted Flask integration test is separate.

WCS-07 remains responsible for shared heatmap contrast, full-path label
geometry, sticky headers and scrolling. Hierarchical path interpretation,
relational observation populations, graph rendering and Structural Uncertainty
changes remain scheduled for later WCS patches. No PAH_Shared source edit,
external service, package download or repository network access is needed.
