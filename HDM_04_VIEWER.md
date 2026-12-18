# HDM-04 — ML_Lab Hierarchical DataMatrix Browser

**User workflow:** Open a CSV/TSV source's **Working matrix** page, select a cell containing serialized JSON, and click **Inspect structured cell**. A separate panel displays **Hierarchy**, **Table**, and **Raw** views. In the provided event fixture, select `[2]` → `attribute6` → `[0]` to inspect `TEST Failed.`. Breadcrumb buttons navigate upward. The parent matrix and original source file do not change.

**Source of authority:** The new `POST /data/source/<signed-token>/matrix/hierarchy` route accepts only the existing signed path in the route. The request carries the exact source identity and selected row/column IDs; the owner reopens and checks them for every request. Parent segments must be typed keys or indexes, and `node_id` must match the deterministic HDM-02 identity for that specific cell/path. Invalid selection, stale source revision, or malformed JSON produces an explicit error; no silent parse repair or invented rows. The route is read-only, does not publish, and returns private/no-store responses.

**View modes:** `open` returns the HDM-02 structured-cell inspection with original text; `children` returns HDM-03-format immediate-child pages; `table` returns a **page-scoped, read-only** tabular preview. On an array of object records, its columns are the ordered union of fields on the *current page*, distinguishing absent keys from explicit nulls; such a page is **not** a complete derived DataMatrix. Other objects and irregular arrays use a key/type/value preview. `raw` returns the exact original string at root and explicitly labeled normalized JSON at descendants.

**Compatibility:** This adds only one dedicated inspection action to the existing PAH_Shared workbench. Legacy scalar editing, profiling, column ordering, duration derivation, matrix export/registration, project selection, and existing UI actions remain in place. No PAH setup/workspace/managed checkout logic was changed. The viewer activates only when both its local asset and owner endpoint are supplied; existing mounts without it continue to work.

**Dependencies:** PAH_Shared with HDM-00, HDM-01, HDM-03 and HDM-04; ML_Lab with HDM-00, HDM-02 and HDM-04. Apply standalone development patches in sequence. Do not manually copy compiled assets or run external services. Make sure your local PAH_Shared checkout is actually the source imported by the ML_Lab process. This sprint does not install, clone, reconcile or update the PAH host's managed modules.

**Limitations:** This sprint supports opt-in JSON from individual scalar matrix cells, not arbitrary XML table relationships; those follow HDM-10. The owner currently fully parses a selected JSON cell on each navigation request, then lazily slices the requested direct child page. Very deep or very large values can be restricted by parser/runtime resources; no artificial dataset-wide record ceiling was added. Nested subtree *selection* and extraction follow HDM-05/06. Live Flask/PAH-host deployment has not yet been verified in this environment.

## Offline tests

```bash
PYTHONPATH="src:$HOME/cluster/PAH_Shared/src" python -m pytest -q \
  tests/test_hdm04_hierarchical_view.py tests/test_hdm04_browser_local.py \
  tests/test_hdm04_route.py tests/test_hdm02_structured_intake.py
```

The route test requires an already-installed local Flask; it skips rather than installing dependencies. The optional Chromium test uses only locally intercepted assets and callbacks, no external requests or live server.
