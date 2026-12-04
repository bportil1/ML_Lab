# WCS-07 — Shared matrix contrast and overflow

## Installation boundary

Apply the paired WCS-07 patch to the standalone PAH_Shared source and reinstall
it in the interpreter actually serving ML_Lab. Apply this patch to standalone
ML_Lab after WCS-06. `readonly_matrix.css` is a new exact allowlisted resource
from PAH_Shared. Its response is not cached across package refreshes. The
version remains 0.4.0; version alone is not evidence of the new asset.
Older installations get a plain readable table fallback, without the shared
heatmap or sticky layout. No other host source or installed module is edited.

## Presentation

Both feature relationship and empirical information matrices opt into one
shared read-only stylesheet. It owns opaque foreground/background pairs for
four relative magnitude bands, a neutral diagonal for measured entropy, and
an unavailable state (dash, never zero). The legacy translucent network
colors and conflicting local heatmap rules are removed. Existing pair
inspection, source-revision checks, named-feature filters, and exports are
retained. Metric updates refresh palette attributes in place. The measured
network matrix lookup now uses tuple-encoded keys rather than concatenating
IDs with slashes. The maximum pair magnitude is computed iteratively, not via
an unbounded function-argument spread.

The axes are bounded and wrapped, with sticky row and column headers and
independent horizontal/vertical scrolling. Very long labels are clipped
within their header boxes; full canonical paths are retained in DOM text and
hover titles. These are display geometry constraints, not data limits. The
shared matrix is excluded from generic grid sorting and pagination, including
when it is populated asynchronously. No estimator, data population, or export
is reduced or sampled by this patch. Interactive label resizing and matrix
virtualization remain deferred; full rendering still scales quadratically.

## Acceptance

The shared palette test calculates the contrast ratio for each opaque pair.
ML_Lab's Chromium tests load the real feature template and a synthetic network
response with the actual controller, CSS cascade and generic grid enhancer.
They verify 24 x 24 cells, long paths, contrast >= 4.5:1, sticky axes, pair
identity, keyboard focus and inspection. Existing feature profiling and
structural uncertainty regression tests also remain applicable. Mounted
Flask and PAH-hosted testing must be performed in the target environment.

Gate B implementation is delivered; live acceptance remains separate.
WCS-08 will address source detection and header-encoded hierarchical CSVs.
