# WCS-01 — Data navigation consolidation

Baseline: ML_Lab-main(8) plus IAW-01 through IAW-13b. This is a navigation-only change; no scientific engine, artifact contract, materialization policy, storage layout, or dataset activation logic is replaced.

## Function inventory and relocation

| Former Post-Collection Utilities link | Destination | Preserved route |
|---|---|---|
| Transform and clean | Tabular Data → Existing datasets, or the opened source's Transform this source action | `/data/transform` |
| Trace provenance | Tabular Data → Existing datasets, or the opened source's Trace provenance action | `/data/provenance` |
| Compare datasets | Tabular Data → Existing datasets; existing Comparison option also retained | `/data/compare` |
| Experiment dataset setup | Open the source table → Use in experiment; retains signed source token and project validation | `/data/experiment/selection` |

The old generic experiment link lacked the required source token; selection is now approached from a concrete dataset, not a tokenless shortcut. XML Data links to the tabular actions and the successful collection export links directly to the exported source and its recorded publication (when available in the unified workbench). The existing XML-specific provenance/recovery and dataset activation actions remain in place. Internal Artifacts remains a contextual Data option with no new catalog. Structural Uncertainty remains accessible as an existing option. The five primary Tools entries are unchanged. Both navigation templates expose exactly two Data subsections. Legacy `/workbench/postcollection` GET bookmarks redirect to the `dataset-actions` section of Tabular Data using mount-aware `url_for`; no writes occur from this redirect.

## Acceptance and scope

- Test sidebar structure, legacy template rendering, link destinations, successful export result actions, and mounted source selection without mutating the source.
- No new processing or visualization ceilings. Existing limit audit remains open; this patch changes navigation only.
- WCS-02 owns persistent state and in-place operations. WCS-03 owns confirmation removal and bulk predictors. WCS-04 owns active logical dataset selection; WCS-05 owns collapsibility. Later WCS patches own profiling, matrices, path/relational hierarchy, and structural analysis. Do not mark these complete here.
- Standalone and PAH-hosted browser acceptance must be verified on a Flask-enabled installation. No changes to PAH_Shared or installed module directories.
