# HDM-10 — Verified XML collection → Hierarchical DataMatrix

**Input:** A signed, owner-authorized project-local `*.csv.collection.json` or `*.tsv.collection.json` produced by the XML collection exporter. The importer does not scan or reopen original XML sources. The published collection manifest, C6 event, source-relative occurrence IDs, full null-aware CSV/TSV tables, and parent keys are verified before every operation.

## User workflow

1. Open **Related XML populations** for a verified XML collection.
2. Under **Hierarchical DataMatrix · verified XML occurrence links**, navigate `main` → declared child population → its declared descendants. The tree displays actual producer occurrence links, while the existing **Open matrix** action remains available for inspecting nested serialized values within an individual table cell.
3. Click **Extract complete subtree** on an occurrence. The viewer switches to the detached linked hierarchy with all its output rows and descendants; **Download detached JSON** saves a self-contained local linked artifact. **Return to verified collection** reopens the source hierarchy.
4. **Download standard HDM bundle** exports the same selected occurrence as a standard `pah-shared.hierarchical-portable@1` extraction (`linked-subtree.hdm.json`), with verified occurrence metadata represented as a nested, typed JSON hierarchy. **Save subtree to project** explicitly reauthorizes the source and publishes this standard bundle to the established HDM-09 artifact inventory. This is opt-in; the source collection remains unchanged.
5. No source files or published collection tables are mutated. The linked-viewer JSON format is distinct from HDM-09, but the separate standard bundle is fully compatible with the HDM-09 validator/publication/import workflow. Neither automatically becomes a scalar statistical experiment dataset.

## Invariants

- `__source_record_id` is an occurrence; `__source_output_id` is an output row. Exploded main output rows may share a record ID; retain all rows under *one* structural node to avoid multiplying child branches.
- A child is linked by `__source_parent_id` to a validated occurrence in the declared immediate parent population, within the same source file. Never infer relationships from `__parent_record`, matching values, or slash-delimited headers.
- Preserve source order, output row identities, original delimited cell values, nested serialized cells, per-column `Comments` reasons, `__source_nested_occurrences`, and explicit null vs empty-string distinctions in a detached extraction.
- Source revisions are pinned to the verified manifest hash and separately scoped owner identity. A changed manifest, provenance event, table hash, missing parent, or mismatched source binding is rejected.
- The read-only project endpoint is `POST /data/collection/<signed-token>/hierarchy`, offering `overview`, `children`, `node`, `extract`, and `portable_extract`. The separate explicit publication endpoint is `POST /data/collection/<signed-token>/hierarchy/publish`; it re-verifies the collection and writes only a new verified HDM-09 bundle under the active project. No external requests are made.
- This traversal reflects **verified published XML collection relationships**, not full XML infoset reconstruction or statistical independence. The server currently verifies and holds complete population tables on each request; scaling and asynchronous paging are HDM-11, and live host integration is HDM-12.

## Offline checks

```bash
PYTHONPATH="src:$HOME/cluster/PAH_Shared/src" python -m pytest -q \
  tests/test_hdm10_xml_linked_datamatrix.py \
  tests/test_hdm10_browser_local.py \
  tests/test_hdm10_route.py \
  tests/test_wcs10_recursive_xml_publication.py
```

The Chromium test runs with all URL requests blocked/intercepted; Flask tests skip if Flask is unavailable. Neither test uploads source material, executes repository commands on the user's machine, nor communicates externally.
