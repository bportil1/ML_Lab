# WCS-08 — Automatic structural source detection and header hierarchy

Builds on WCS-07. No new dependencies, database, or data writes in the adapter.

## User workflow

1. In Data, activate a CSV/TSV, then enter Structural Uncertainty and choose Use active dataset if an older view is retained. Or open a project file directly using Automatic detection.
2. The associated verified XML collection publication takes precedence over parsing header paths. Invalid recorded publications report an error; they do not silently become flat tables. Select a legacy manifest explicitly with the legacy table-only adapter when intentionally inspecting its verified companion table without original hierarchy. A manifest with no recorded provenance is reported as legacy table-only. This route verifies the main table, not the original topology or child populations.
3. Ordinary tables remain flat. Absolute slash-delimited headers with at least one multi-segment path become a tree beneath a synthetic table root. Non-absolute headers in a mixed automatic table remain literal columns. Dot, double colon, relative slash or other delimiters are explicit choices under Advanced source interpretation. Backslash escapes the delimiter or another backslash; braces at the beginning of a segment (including after @) preserve Clark-style namespace URI text. Paths are case-sensitive and not whitespace-normalized. Empty segments and distinct headers decoding to the same path are rejected. Select Flat CSV/TSV to preserve literal headers. Select Open and verify file again to apply a corrected interpretation.
4. The detected header hierarchy preview lists the exact column mappings. Open Explore source graph to use the existing PAH_Shared viewer. Selecting a bound node makes its matching column available in the existing atomic inspector. All HIA requests using declared mappings validate those mappings on the server; no arbitrary prefix-to-variable mapping is accepted for header-derived sources.

## Scientific and compatibility contract

- Header-derived topology describes declared grouping, not original XML occurrences, causal edges or conditional independence. No new structural occurrence samples are created. Grouping nodes with no original column have no direct observations. Prefix-as-variable nodes retain their own observations as well as their children. Table root is a synthetic grouping node, so its depth is zero; absolute path segments start at depth one.
- Exact headers identify variables and cells. IDs for decoded prefixes are deterministic SHA-256 hashes of segment tuples, independent of column order. Distinct literal vs parsed segments do not merge. Empty cells remain empty, and values (including leading zero IDs) remain strings. Numeric typing/discretization and missingness interpretations are not inferred here. No table population is joined to another.
- Path-derived revision binds source path, byte checksum and header interpretation. Ordinary literal-table fingerprints and object representation remain backward-compatible. Previously persisted explicit `tabular` views retain flat interpretation; use active dataset again or reopen with Auto. Verified XML paths are persisted as internal publication references rather than raw-file selection. Older Auto collection selections may require reopening after the adapter changes.
- Other adapters continue to support raw XML (structure only), nested JSON, canonical structured objects, graph projections and explicit hierarchy handoff. JSON schemas with unsupported recognized contract versions fail with an actionable error. Other advanced adapters are still accessible, including the explicit legacy manifest table adapter.
- No new fixed operation-size limits. Removed 400-character source path gate; project containment, no-symlink checks, exact header uniqueness and CSV row-width validation remain. Existing optional administrator byte policy remains. Complete topology and observation rows still reside in memory; future shared streaming/virtualization work remains deferred.
- This patch does not connect child-table populations or recover repetition counts from header paths. WCS-09–11 establish those contracts; WCS-12–16 consolidate hierarchy-first visualization and contextual analysis.

## Acceptance

`PYTHONPATH=src python -m pytest -q tests/test_wcs08_header_hierarchy.py`

Regression coverage includes absolute and custom paths, namespace/attribute escapes, ambiguous headers, original XML precedence and tampering, active dataset handoff, revision isolation, actual existing HIA level estimator, and 150 structural levels / 1,001 columns. Mounted Flask test included but requires the target environment. No live PAH/browser rendering was validated locally. Legacy table-only regression tests now explicitly request that legacy adapter; new tests exercise automatic original XML resolution.
