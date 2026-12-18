# HDM-06 — ML_Lab owner extraction and recursive reopen

**Status:** offline implementation and targeted tests complete. No source mutation, project publication, system discovery, remote calls, or PAH setup changes.

## User workflow

1. Open **Working matrix** → select a cell → **Inspect structured cell**.
2. Navigate to any node (for example `Events → [2]`), then **Select current subtree**; optionally select other disjoint roots.
3. Choose **Extract selected subtrees**. ML_Lab rereads the authorized source cell, checks its revision, exact row and column, validates the HDM-05 recipe, recomputes every selected node identity, and extracts all descendants.
4. A **Detached subtree artifact (not saved)** section appears beneath the source browser. Open any root, navigate its children, and switch between hierarchy, table, and raw views. The original source and working matrix are untouched.

Extraction returns a `pah-shared.hierarchical-subtree-extract@1` envelope with individual JSON-text root contents, provenance, source hash and content fingerprints. Whole-cell extraction preserves original cell bytes as text. Descendant extraction preserves JSON types, key/array order and original numeric lexemes but may normalize whitespace and string escaping. Multiple roots remain separate entries; they are never silently merged or flattened.

## Owner API

`ml_lab.data.hierarchical_extraction.extract_owned_structured_selection(path, payload, ...)`: only a caller-provided trusted path is accepted, never a source path from client JSON. Used through the signed `/data/source/<token>/matrix/hierarchy` endpoint, `mode: "extract"`.

`ml_lab.data.hierarchical_extraction.browse_detached_structured_extraction(artifact, browse_request)`: checks artifact integrity and re-roots the requested selected subtree, using only artifact contents. The existing hierarchy endpoint supports `mode: "detached"` with `artifact` and an inner `browse` request; the backend read/reopen function itself does not access the original source. Detached browse accepts only `open`, `children`, `table`, and `raw`, with explicitly matched derived source/row/column identity and root index.

An extracted node's new hierarchical root has no dangling source parent. The original node ID and typed structural path remain in `extraction_provenance`, separate from the derived root identity. The original matrix and its revision are unchanged.

**Security:** Detached artifacts are untrusted structured data, not access tokens. SHA-256 checks detect changes but are not signatures or authorization. All source reads remain gated by the signed file path and pinned revision. Route responses use `private, no-store`. Client-held artifacts are transient and disappear on page reload; HDM-09 will add deliberate persistent storage and import/export workflows.

**Constraints:** HDM-06 currently extracts complete selected JSON subtrees in memory; data can be large and runtime parser/memory limits may apply. No artificially imposed total-node cap or silent truncation was added. The current scalar matrix remains unchanged. A separate child DataMatrix and transformations follow in HDM-07–08.

**Offline verification:** `tests/test_hdm06_subtree_extraction.py`, `tests/test_hdm06_browser_local.py`, and `tests/test_hdm06_route.py` (Flask-gated). Existing HDM-00/02/04/05 regression tests are retained.
