# WCS-03 — Confirmation cleanup and bulk predictor selection

## Workflow behavior

- Collection review communicates compatible structural variants in text. Its
  form supplies the existing review-policy flag, not export authorization.
  Incompatible sources, record-root checks, field/rule validation and source
  fingerprints remain authoritative.
- Consolidated export offers **Generate or replace consolidated dataset**.
  Clicking this named POST action (`export_replace`) authorizes replacement at
  the explicitly selected destination. Preview is read-only. Legacy `export`
  clients retain the previous `confirm`/`overwrite` contract. No persistent
  permission flag or automatic write is added. Recovery uses explicit replay
  or regenerate actions and retains its refusal to replace existing outputs.
- Single-file XML uses **Create or replace dataset** after the existing
  preview-signature gate. Transform uses **Create or replace derived dataset**
  after preview. Notes describe replacement rather than asking for a checkbox.
  Original source protections and backend verification remain in place.
- The WCS-02 transport recognizes the new write actions for busy-state and
  ambiguous failure warnings. Draft resume still uses only review/validate/
  preview and cannot replay a write. No write action is stored as permission.

## Predictor selection

The C4 shared recipe, single-file XML selector, active dataset selection and
experiment dataset mapping provide Select all predictors and Clear selection.
The delegated controls count the entire catalog, including rows hidden by
paging/filtering. Bulk selection emits one input event after updating fields so
WCS-02 invalidates the previous recipe validation. Selected targets are not
reclassified by bulk selection. Explicitly chosen metadata is preserved by
Select all but can be cleared; bulk selection never opts into metadata.
Verified XML collection main tables default to excluding `Comments`,
`__source_file` and `__source_row` from features. Ordinary CSVs retain their
column semantics; the same names are not automatically classified as metadata.
Other population-specific metadata will require the relational contracts in
WCS-09–11. Explicit feature mappings on existing experiment revisions are not
rewritten. Predictor form parsing uses the platform representable maximum,
consistent with IAW-13a, rather than a fixed default size or field-count cap.

## Acceptance and scope

The scientific policy controls (strict missingness, grouped vs independent
observations, factorization, opt-in publication, CPT fitting policy) are not
redundant write acknowledgments. They remain explicit; later structural UI work
can present them more clearly without silently selecting assumptions. The
single-file XML preview confirmation remains the existing signature gate.
Structural Uncertainty overhaul, shared active context, collapsible sections,
legacy global limit audit, and shared graph loading remain separate sprint work.

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs03_predictor_selection.py
 tests/test_wcs02_xml_workflow.py` (on one line). The new tests include a
10,001-field delegated JavaScript harness and a mounted Flask route test for
preview, replacement and non-overwriting recovery. Mounted route and live
browser acceptance must be checked in the installed environment; the harness
is not a substitute for a real browser. Host HTTP body policies remain outside
this patch. No network access or dependency installation is required.
