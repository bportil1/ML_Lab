# WCS-02 — Persistent XML workflow state and in-place operations

Baseline: WCS-01, IAW-13b. This is a progressive enhancement of existing
server-rendered XML collection routes; scientific engines, verification,
producer manifests, project containment and materialization contracts are
unchanged. No new dependency, storage database or processing ceiling.

## Workflow behavior

- Collection inventory, review, C4 recipe configuration and validation, C5
  preview/export and C6 provenance use the existing GET/POST routes through
  same-origin fetch. Only the main XML workspace content is exchanged, not
  the full document, shell or navigation. The original HTML forms still work
  if JavaScript is unavailable. Inventory-to-review actions submit the
  existing filters directly, removing the intermediate empty review form.
- Native HTML validation remains in effect; submitter-specific mode and
  `formaction` are respected. Repeated source and field names are sent as
  repeated form values, including rows hidden by table pagination. JSON
  attachment downloads do not replace the current view.
- Only one operation may be in flight within the XML workspace; submitted
  controls are inert while pending. A Back navigation increments a view
  epoch so a late response cannot overwrite another view. A pending write
  is not cancelled or automatically retried. Check the publication before
  retrying after an ambiguous transport failure.
- Server validation errors and transport failures are shown in the existing
  view without discarding inputs. A successful same-stage response retains
  the scroll position and attempts to restore button focus. Cross-stage
  actions focus the new main content. Browser Back/Forward restores live DOM
  snapshots (including table and form state) during the same document life.
  Restored views are marked historical and prior overwrite/confirm permission
  is cleared. The existing server continues to reverify every explicit
  extraction request. A C4 field or rule edit disables the old validated
  preview until validation runs again.
- When leaving XML for another tab, the most recent editable collection form
  is retained as an optional browser-session draft. A **Resume XML collection
  draft (revalidate)** action explicitly reloads the appropriate read-only
  inventory/review/recipe/preview. It never automatically reruns a write,
  restores overwrite permission, or treats a saved draft as verified data.
  The draft is keyed by project scope, random registered Blueprint instance
  identity and mounted URL prefix. Browser storage is optional and subject
  to browser quotas; failure to save a draft does not block any operation.
  A server restart creates a new instance identity, and therefore does not
  restore the previous instance's drafts. This is not cross-restart durable
  session persistence. Drafts are local to the browser session, not uploaded
  anywhere or copied to another project. Ordinary browser session storage is
  not a security/authorization boundary.
- Existing XML graph, path autocomplete, grid enhancement, workbench context
  and readiness refresh behavior is reused after each workspace update. The
  response must identify the same project and registered instance. No remote
  URLs, external scripts or arbitrary response scripts are loaded.

## Boundaries and remaining work

- Single-file XML, typed XML, source/catalog routes and non-XML tabs retain
  their existing navigation. WCS-04 will establish a shared active logical
  dataset. WCS-05 will standardize collapsible state. WCS-03 will remove
  confirmation checkboxes and add bulk predictor selection. No change to
  current scientific meaning, repeated-branch semantics or export approvals.
- This implementation exchanges the main HTML region rather than introducing
  fine-grained JSON APIs or persistent server-side workflow jobs. Each
  operation still executes its existing verification and parsing. Large
  rendered tables/history consume browser memory; virtualization and backend
  optimization are separate planned work. No arbitrary operation limits are
  introduced.
- Session draft reopening revalidates rather than restoring a saved analysis
  or publication result as current. Live standalone and PAH-mounted testing
  remains required. Flask is absent in the patch environment, and Chromium
  navigation to intercepted loopback fixture URLs is blocked by the runner's
  administrator policy; do not change that policy to run tests.

## Local verification

```sh
PYTHONPATH=src python -m pytest -q tests/test_wcs02_xml_workflow.py
```

The test file contains Jinja markup tests and optional Playwright/Chromium
fixture tests for browser state, repeated form values, edit invalidation,
error retention, read-only draft reopening and instance isolation. The
browser tests use intercepted local fixture responses rather than running the
real Flask application. They must be supplemented by live hosted acceptance.

Manual acceptance: inspect a collection, review selected files, configure and
validate the recipe, change a rule and revalidate, preview and export once.
Confirm that the document remains loaded, path controls and graph/table
interactions continue working, invalid recipe errors preserve inputs, Back
restores prior view, and returning from Feature Profiling offers read-only
resume. Verify the actual publication, and check that another project or
instance does not offer the draft. Never replay a previous export to restore a
view.
