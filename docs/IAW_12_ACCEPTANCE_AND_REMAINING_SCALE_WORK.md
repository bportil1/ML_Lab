# IAW-12 — Internal artifact acceptance and remaining scale work

## Status

Patch 12 of 12, based on IAW-11. Implementation delivery is separate from
acceptance. Gate D remains open until live standalone and PAH-hosted checks
pass. No external ingestion, storage redesign, or HSQA_DBN migration is
initiated. Use only standalone source repositories and local resources.

## Acceptance commands

```sh
PYTHONPATH=src python tools/iaw12_acceptance.py
PYTHONPATH=src python tools/iaw12_acceptance.py --sources 20 --records-per-source 500 --trace-memory
PYTHONPATH=src python -m pytest -q tests/test_iaw*.py
PYTHONPATH=src python tools/hia12_acceptance.py
```

The synthetic runner uses isolated temporary projects, includes unrelated XML
excluded by explicit selection, missing paths, a separate repeated child
population, verified handoff, analysis publication, read-only reopening and
lifecycle checks. It reports per-stage wall-clock seconds, total file bytes,
counts and optional Python allocation peak (not process RSS/GPU memory).
Workload arguments are not processing limits. It does not launch Flask/PAH or
assert live browser success. Redirect stdout explicitly to preserve a baseline.

## Observed synthetic baseline (local working container)

Python 3.13.5, ML Lab 0.32.0, one uninstrumented run, no memory tracing.
These timings are observations, not performance thresholds or hardware claims.

| Stage | 4 main / 8 child rows | 2400 main / 4800 child rows |
|---|---:|---:|
| Inventory | 0.002 s | 0.043 s |
| Structure comparison | 0.002 s | 0.042 s |
| Recipe | 0.003 s | 0.043 s |
| Materialization | 0.024 s | 0.436 s |
| Discovery | 0.002 s | 0.006 s |
| Handoff | 0.011 s | 0.490 s |
| Atomic analysis | 0.001 s | 0.098 s |
| Publish | 0.021 s | 0.424 s |
| Result reopen | 0.002 s | 0.006 s |
| Source reopen | 0.016 s | 0.465 s |
| Lifecycle | 0.004 s | 0.011 s |

The larger workload selected 12 XML files and excluded one unrelated file;
600 missing main values were preserved. Both had seven nodes and six edges.
The larger project contained 478208 file bytes. Repeated source verification
and binding are candidate hot paths; these small measurements do not establish
that a database change is warranted. Profile larger and real local workloads
before optimization. No exact historical estimator replay is claimed.

## Hosted and standalone manual acceptance (pending)

- [ ] Start the existing standalone UI; repeat all steps with a real PAH-hosted
  instance and installed PAH_Shared. Do not edit installed module directories.
- [ ] Create XML collections with same structure, missing paths and unrelated
  inputs. Explicitly select sources; retain child populations separately.
- [ ] In Data > Internal Artifacts verify manifest, members and producer lineage.
- [ ] Open in Structural Uncertainty without manually entering a file path.
  Check original node IDs, levels, canonical mappings and missingness.
- [ ] Select node, branch, level and network scopes, check supported metrics;
  ensure no independence claim or implicit child joins. An exploded collection
  must be structure-only unless a supported explicit policy exists.
- [ ] Exercise graph controls: full screen, separate window, selection,
  pan/zoom and exports. Compare exported counts to the complete graph.
- [ ] Run-and-save analysis explicitly, reopen publication and verify source
  lineage/configuration/report. Tamper only with disposable fixture copies;
  stale selections must be rejected. Verify isolation using two projects.
- [ ] Exercise existing manual source intake and the other Data/analysis tabs.
- [ ] Capture actual timings and resource usage on local large workloads.
- [ ] Record any regression; keep Gate D open until fixed and revalidated.

## Scale policy and completed work ledger entry

IAW-10/11 removed arbitrary limits in the internal artifact, XML collection,
HIA and representation paths. IAW-12 removes fixed structural comparison and
retention candidate/row/state ceilings, categorical model variable/state/CPT
ceilings, exact query assignment/outcome ceilings, model editor length ceiling,
recipe snapshot size/source/inventory count ceilings, feature cache byte
ceiling, experiment result/history byte and history row ceilings, experiment
comparison run/result-count ceilings, and fixed dependency matrix sizes.
Explicit caller budgets are retained for backward compatibility and reported
as such. Existing saved studies with numeric budgets still honor those values;
new studies use null/unlimited by default. No implicit approximation is added.
Exact enumeration remains exponential and may exhaust actual hardware.

Remaining work, not a global unlimited-operation certification:

- Legacy previews still have explicit preview record/subtree limits, and
  experiment visualization has chart-count and display-sampling limits. Audit
  all display/export paths so complete exports are available separately.
- Audit remaining legacy model/training configuration ceilings, experiment
  registry pagination consumers and framework/host request constraints. Do not
  mistake an ordinary page size for a total operation limit.
- Preserve mathematical validation (minimum support, probability normalization,
  supported estimator domains), security and caller-explicit budgets.
- PAH_Shared graph engine must be audited in its standalone checkout. ML_Lab
  currently has a diagnostic for a legacy shared-viewer node/edge rejection;
  the actual shared engine is not in this patch's checkout. A reusable chunk
  loader should eventually support progressive viewport/neighborhood loading,
  indexing and full export; the complete scientific graph and computations
  must remain independent of the visible subset.
- Generic historical relocation and legacy producer evidence gaps remain as
  documented in IAW-11. Live host acceptance remains open.

Universal Roadmap and separate completed/pending ledgers were not available
as authoritative working files; this entry is for later reconciliation. Keep
external ingestion and general DBN parity migration deferred. IAO optimization
is gated by actual measurements and live acceptance; no schema redesign here.
