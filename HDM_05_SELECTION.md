# HDM-05 — ML_Lab subtree selection preview

The existing signed `POST /data/source/<token>/matrix/hierarchy` owner endpoint now also supports `mode: "selection_preview"`, with the same path token, source revision, row/column checks, and `private, no-store` policy as HDM-04. The browser never supplies a path to resolve; the owner rereads the original authorized CSV/TSV cell.

Request fields: `mode`, the exact original `source`, `row_id`, `column_id`, the full `pah-shared.hierarchical-selection@1` recipe, and optional nonnegative `sample_offset` / positive `sample_limit`. The owner validates the recipe, recomputes selected node IDs from typed paths, rejects nonexistent roots or overlaps, and returns a `pah-shared.hierarchical-selection-preview@1` response.

Preview semantics:

- `totals`: full-cell structural node counts, selected and excluded node counts, object-valued array child counts (**structural record nodes**, not scientific samples), explicit null counts, and missing peer fields. Missing peer fields count absent keys relative to the observed union of keys inside a homogeneous array of objects; this is different from explicit JSON `null`.
- `roots`: each selected subtree's node ID, local display label, type, immediate child count, exact included node count, structural record count, null count, and observed peer missingness.
- `samples.included` / `samples.excluded`: separately paginated preorder node identities and typed structural paths. Sample pages are *only previews*, never complete child-matrix exports. A page's absence of an identity does not imply exclusion from the selection.
- `selection_fingerprint`: deterministic SHA-256 of the exact recipe for matching requests; it is not an authorization token.
- No ingestion/extraction/export/registration path is invoked. Original cell text, original file contents, source rows and normal matrix workflows remain unchanged.

**Known limits:** the current HDM-04/05 implementation reparses an authorized JSON cell and walks the entire in-memory value to obtain exact totals. The traversal is iterative, but parser, memory, and runtime constraints still apply; HDM-11 addresses scale. A recipe cannot yet combine different source cells. HDM-06 adds actual lossless subtree extraction; HDM-07/08 address derived matrices and branch projections.

**Verification:** local Python and JavaScript tests, local request-intercepted Chromium browser when installed. The live Flask endpoint and running PAH host were not independently verified in the development environment.
