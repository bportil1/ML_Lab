# WCS-05 — Collapsible navigation and workbench sections

## Scope and behavior

WCS-05 is a presentation-only extension of WCS-01 through WCS-04. It does not create another data store, change scientific contracts, modify active-dataset selection, or initiate a computation. The existing five primary routes and their contextual links remain intact.

- The Tools rail, Data subsections, active section options, existing tools, saved-work section and Structural Uncertainty sub-navigation have collapsible controls. The current link and its readiness remain visible when a navigation group is collapsed; the active dataset summary and page title remain visible independently.
- Fixed settings, workflow stages, diagnostics and result panels in the Data, XML, feature, representation, comparison, structural, and model workbenches use a common native button control. HIA node/neighbor/branch/level/network panels and the sandbox can be collapsed independently. Existing native details/summary disclosures remain usable; fixed disclosures that are not owned by a scientific controller also persist their user-selected state.
- Collapse does not replace or remove the panel's input, form, graph, table, or result nodes, or change their existing `hidden` attributes. No input is disabled by this feature. Existing header actions remain available. A native required-field validation failure reveals collapsed ancestors so the invalid control can receive focus. Hash navigation also reveals collapsed ancestors without altering the saved preference.
- For collapsed panels, existing ARIA live regions, alerts, and explicit progress markers are mirrored as text; hidden statuses are excluded. Standalone error/status panels, active dataset context and high-level summary metrics remain visible. Live status mirrors are updated by a coalesced mutation observer only while the section is collapsed.
- No processing ceilings or new scientific dependencies are introduced. Browser preferences contain only open/closed flags, not data, source paths, credentials, or write authorization.

## Preference and lifecycle semantics

The namespace includes the existing opaque project scope, registered ML_Lab instance token and the mounted index URL. Preferences use sessionStorage, with in-memory fallback if storage is unavailable. They survive page navigation/reload in the same browser tab and server instance, not a new browser session or server restart. Missing scope/instance/mount disables persistent storage instead of sharing preferences across instances.

Fixed server-rendered sections have explicit template-scoped identifiers; keep these identifiers stable when reorganizing templates. Repeated data-dependent row/card disclosures are intentionally not persisted under shared keys, and controller-owned disclosures (e.g. factorization) retain their existing semantics. Those controls are not removed. Summary/status blocks are not hidden behind extra disclosures. No global collapse of the entire page or host navigation is introduced.

WCS-02's `mlwb:xml-view` notification hydrates newly inserted sections and reapplies preferences to restored DOM without re-creating controls. Keyboard activation uses native buttons and details summaries. This change does not replace the WCS-02 transport or add a full frontend router.

## Acceptance and remaining work

Run:

```bash
PYTHONPATH=src python -m pytest -q tests/test_wcs05_collapsible_sections.py
```

The tests compile all templates, verify stable static keys, and execute the real controller/CSS in inline Chromium fixtures: keyboard toggles, original DOM and form state, live status and error updates, active-link visibility, WCS-02 view replacement/restoration, preference isolation, denied storage, native validation and a controller-updated status heading. The fixture uses an in-memory storage shim because it runs on `about:blank`, not a mounted Flask origin. It does not establish real hosted sessionStorage, actual mounted graph renderer resizing, or complete end-to-end Flask behavior.

Live acceptance (standalone and PAH-hosted) remains required: perform an XML collection inventory → recipe validation → preview → export with sections collapsed and expanded; move through all workbench tabs and check that preferences and dataset context remain correct; check actual graph/table interaction after reopening, dynamic job status, keyboard focus, and a second simultaneously registered instance. Gate A is not fully accepted until those checks pass. Phase B follows with WCS-06 feature profiling consolidation and WCS-07 matrix readability. IAW remaining arbitrary-limit audits, shared graph chunk loading and database optimization retain their previous deferred/open status.
