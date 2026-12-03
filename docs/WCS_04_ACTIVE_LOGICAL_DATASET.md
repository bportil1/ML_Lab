# WCS-04 — Shared active logical dataset

## Contract

The existing `workbench_instances` experiment/revision pointer remains authoritative for Data, Feature Profiling, Representation, Comparison and compatible model consumers. New dataset references pin the adjacent collection manifest checksum as well as table identity, schema, roles and provenance. Historical references lacking the additional field are verified using their original contract; no historical revision is rewritten. For a historical XML selection, the current verified publication is pinned when its structural view is opened, not retroactively claimed as its historical manifest. Reselect it to establish a new full dataset reference.

`/api/workbench/context` reports a logical dataset summary, including selected table, population, manifest, artifact identity and separately inventoried child tables when verification succeeds. The banner inspects only the selected collection rather than scanning every publication. A verified collection is not necessarily ready for empirical HIA: the existing bridge reports actual hierarchy and binding availability.

Structural Uncertainty defaults to the active table on first entry or after a generation change. For a verified XML collection the IAW bridge provides original topology and eligible aligned observations; it never falls back to flattened headers if a collection manifest is missing, invalid or cannot be opened. An ordinary CSV uses the existing flat adapter until WCS-08. Child populations are not implicitly joined. The existing manual file / internal publication opening route remains available as a clearly marked view override; use active dataset resumes the shared selection. Clearing the structured view does not clear the active dataset.

The optional `workbench_structured_view` table in the existing v3 project-local experiment store replaces the old path-bearing structural cookie. It stores only the view mode and a verified reference scoped to instance and active generation. No data bytes, graph cache, new registry, new database or schema-version bump. A generation check guards writes; the existing workbench cookie scopes browser sessions. Old structured cookies are ignored; reopen the desired manual source after updating. Mounted URLs generated for graph and HIA operations carry revision and generation; old rendered analysis forms also carry these pins. Old results are marked stale on context refresh. This does not remove archived results or run analyses automatically.

The structured routes no longer impose fixed request body size limits or truncate the submitted model text. They retain JSON shape, source fingerprint, explicit-action headers, mapping and path validation. Existing form parser allowances now include the structured form route. Explicit host HTTP policy and physical resource constraints remain unchanged. No new arbitrary row or graph ceilings.

## Acceptance

- Export/activate a verified XML main table. Open Feature Profiling, then Structural Uncertainty: no second path selection; original topology and eligible bindings appear.
- Select a different dataset. Old graph/HIA calls and old rendered forms must reject the stale selection; reopening uses the current table. Browser instances and project roots remain isolated.
- Confirm a known collection without a verified original hierarchy does not become a fake flat graph.
- Use a manual source and then Use active dataset; clear the view without removing the active table.
- Confirm separate children remain inventoried, not joined or treated as independent samples.
- Run `PYTHONPATH=src python -m pytest -q tests/test_wcs04_active_logical_dataset.py` and the WCS/HIA regressions.

## Scope and outstanding work

WCS-04 shares identity and source context, not a new frontend router. Inter-tab navigation still loads pages; WCS-02 collection in-place operations remain intact. The existing verified bridge may repeat costly checks; cache and database tuning remain deferred. Producer discovery for the full bridge retains its conventional output-directory policy. Path-header hierarchy reconstruction, arbitrary-depth relational populations, automatic variable selectors, and primary hierarchy visualization remain WCS-08–16. Graph chunk loading belongs to PAH_Shared. The HTTP transport audit outside these routes remains open. Flask/mounted browser acceptance must be run in the user's local environment; do not claim it passed based on headless tests.
