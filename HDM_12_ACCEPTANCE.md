# HDM-12 — Hierarchical DataMatrix: owner workflow and acceptance record

**Status:** HDM-00–12 implementation/verification sequence delivered for **offline testing**; **live PAH and Flask deployment acceptance remains pending**. All operations described below use owner-authorized local data; no network services, Git operations, or PAH-managed installation changes are part of the patches.

## User workflow A — JSON inside a matrix cell

1. In **Data → Tabular Data → Working matrix**, select a cell containing serialized JSON. Click **Inspect structured cell**. Parsing is opt-in; the ordinary scalar cell and its exact text are retained.
2. Switch between **Hierarchy**, **Table**, and **Raw**. Hierarchy follows typed paths such as `Events → [2] → attribute6 → [0]`; the table is a page-scoped preview, **not** an automatically flattened dataset.
3. Select one or several disjoint subtree roots and inspect **selection preview**. Conflicting ancestor/descendant selections, stale revisions, and invalid identities fail closed.
4. Choose **Extract selected subtrees**. Detached values remain browsable after the original source changes. For an array of objects, explicitly preview/materialize a child DataMatrix; select/reorder fields and rows for a projected DataMatrix. Nested arrays (such as `attribute6`) remain typed cells.
5. Choose **Save extracted hierarchy**, **Save child DataMatrix**, or **Save selected projection** as appropriate. The authoritative local project copy is `analysis/data/derived/hdm-<id>/bundle.hdm.json`, accompanied by `manifest.json` and optionally a CSV/TSV view. Use **Load saved hierarchies** to reopen and inspect nested values independently of the original source.

**Example result:** An `Events` cell with four `{attribute1, ..., attribute6}` records can yield a child matrix with four rows and six columns; projecting only `attribute6` and `attribute3` preserves that explicit column order and each `attribute6` array. Extractions do not overwrite original rows or source files.

## User workflow B — linked XML collection

1. First produce a verified ML_Lab XML collection using the existing collection exporter; open **Related XML populations** on its signed, authorized published manifest.
2. In **Hierarchical DataMatrix · verified XML occurrence links**, navigate the producer-declared `main → child → descendant` occurrence relationships. Exploded main output rows remain grouped under their **original occurrence ID**, not multiplied into fake child instances.
3. Select an occurrence and **Extract complete subtree**, or **Download complete subtree (streamed)** for large linked JSON extracts. The latter uses a temporary local disk-backed index and complete checksum-validated linked JSON, not the standard portable format.
4. If a portable project artifact is needed, choose **Download standard HDM bundle** or **Save subtree to project**. These remain in-memory HDM-09 operations. Reopen saved bundles through the project inventory. Original XML sources and published population tables remain unchanged.

Only producer-verified links count as parent/child relationships: names, slash-delimited headers, matching values, and output-row numbers are **not** sufficient. XML linked JSON, a standard `.hdm.json` bundle, and CSV/TSV companion files are distinct formats.

## Source, storage, and downstream boundaries

- All writes are explicit local project publications; ownership and path checks are ML_Lab responsibilities. Reopening a published bundle is possible after the input changes, but a **new** source extraction/save must pass the current source revision and integrity checks.
- Project publication (`published: true`) is **not** ordinary scientific dataset registration (`registered: false`). Before feature analysis or model training, a consumer must explicitly choose the observation unit, select/transform eligible fields, and register an appropriate scalar dataset. Neither nested JSON items nor XML occurrences are automatically statistical samples.
- The authoritative bundle preserves values, typed JSON, identities, provenance, null/absent distinctions, selected row/column order and exact numeric lexemes. CSV/TSV companions encode `\\A` absent, `\\N` null, and `\\E` empty; they are not authoritative imports.
- The disk-backed XML index is scoped to the authorized collection manifest and invalidated when verified source metadata changes. Initial verification/indexing still scans every row and consumes local temp space; full-checksum verification remains mandatory for complete exports and saves.
- Large individual JSON cells and HDM-09 standard portable/project-save operations still materialize in memory. There is no claim of constant memory, infinite depth, instantaneous indexing, or unlimited physical resources.
- No automatic network calls, remote source acquisition, repository searches, modifications to the host launcher, or changes to PAH-managed module checkouts are introduced.

## Offline acceptance tests

Apply all earlier incremental HDM patches **in order** to both standalone development repositories, then apply HDM-12. In ML_Lab, with PAH_Shared loaded from the corresponding standalone source:

```bash
PYTHONPATH="src:$HOME/cluster/PAH_Shared/src" python -m pytest -q \
  tests/test_hdm*.py tests/test_xml_collection_provenance.py
```

The new `tests/test_hdm12_end_to_end_acceptance.py` composes the entire JSON-cell extraction→ordered projection→project publication→reopen→stale-source boundary, and the XML verified occurrence→navigation→complete in-memory/streamed extraction→portable save→reopen process, including foreign-workspace source rejection. Previously delivered browser-local tests cover hierarchy/table/raw views, selection, extraction, projection, save/reopen, and XML streaming callbacks with all requests kept local/intercepted.

Run shared tests independently in PAH_Shared:

```bash
PYTHONPATH=src python -m pytest -q tests/test_hdm*.py
node --test tests/*.mjs
```

Optional Flask route tests may **skip** if Flask is not installed. A passing local Chromium test **does not establish** that the actual Flask route or PAH host is configured correctly.

## Deployment acceptance checklist — not yet executed

- Launch standalone ML_Lab with both patched repositories imported at the intended versions; confirm no stale `PAH_Shared` installation shadows the source under test.
- From an authorized project, open a real matrix cell in the live UI, navigate/paginate, select, extract, materialize, save and reopen. Confirm source bytes do not change and status/errors appear next to the active controls.
- From a verified XML collection, browse linked populations and download the complete streamed subtree through the **live Flask HTTP route**. Verify the saved file against `validate_linked_extraction`, including checksum, complete node count, and absent/null provenance.
- Exercise two PAH workspaces/instances concurrently with independent projects; verify source tokens, cache scoping, project inventories and publication paths cannot cross boundaries.
- Reject stale source edits, tampered manifests/bundles, malformed nested JSON, forged node IDs, symlink escapes, and unauthorized project paths without partial publication.
- Confirm that large-data workloads page rather than freezing the interface; measure memory, indexing latency, temp storage and browser response time on actual hardware. No synthetic benchmark substitutes for this acceptance.
- Confirm published hierarchical artifacts do **not** silently appear as registered scalar experimental datasets, and all existing scalar matrix editing/profile/export workflows still operate.

**Acceptance disposition:** Offline HDM-12 regression and integrated fixtures are verified by the tests recorded with the patch. Live Flask/PAH workspace acceptance is **open** until someone runs the above checks on the installed application. This is not a claim that the host was tested or installed.
