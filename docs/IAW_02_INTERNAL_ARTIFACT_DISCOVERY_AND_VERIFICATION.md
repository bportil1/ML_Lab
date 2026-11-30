# IAW-02 — Read-only internal artifact discovery and verification

Status: **implemented; read-only API only**. Baseline: `ML_Lab-main(8).zip` with IAW-01 applied. No UI, migrations, indexing, automatic ingestion or producer writes are introduced here.

## Public API

```python
from ml_lab.artifacts import discover_internal_artifacts, resolve_internal_artifact

report = discover_internal_artifacts(project_root)
for item in report.artifacts:
    print(item.descriptor.artifact_id, item.descriptor.kind,
          item.verification.status, item.verification.authoritative_lineage_verified)
for issue in report.issues:
    print(issue.path, issue.status, issue.detail)

# One artifact, not manually selected constituent files:
artifact = resolve_internal_artifact(
    project_root, primary_path="analysis/data/xml_collection.csv.collection.json"
)
if artifact.verification.status != "verified":
    raise ValueError("Resolve/repair the existing artifact before analysis")
```

`resolve_internal_artifact(..., artifact_id=...)` is also available. Identical content IDs occurring at several project-local locations are ambiguous; supply the exact project-relative manifest path instead. Only **internally generated** artifacts have support in this version. External data imports remain explicitly deferred.

## Discovery authorities

| Kind | Detection | Verified members | Observation classification |
| --- | --- | --- | --- |
| XML C5/C6 collection | `*.csv.collection.json` / `*.tsv.collection.json` in known project output roots | Exact sibling CSV/TSV; all declared child tables; recorded C6 event; SHA-256, headers, row counts and C5 encoding contract | `aligned_records` |
| Typed XML preview | Immutable content-hash JSON in `artifacts/xml_typed_previews/` | Filename hash, bounded snapshot semantics and producer's native verifier | `structural_only` |
| Typed XML records | Immutable content-hash JSON in `artifacts/xml_typed_records/` | Manifest hash, complete JSONL stream hash/length and producer's native verifier | `structural_only` |
| Experiment output | Previously registered **output** file in existing `analysis/ml_lab/experiments.sqlite3` | Recorded path, size, SHA-256. Existing registry is queried read-only; never constructed/migrated | `unknown` |

The last classification is intentional: the experiment registry does not prove that a CSV is an aligned population or that a model output is a scientific report. The typed XML formats are structural representations and do not count as aligned observation populations.

The scanner visits `analysis/`, `artifacts/`, `data/` and `outputs/` if they exist, without following directory links. This intentionally excludes arbitrary project files and external datasets. A generated collection in a nonstandard directory can be moved into a recognized project output root (without editing its contents) for discovery; future versions may support configured additional approved output roots. Original producer file paths in manifests remain historical **descriptions**: the resolver only opens validated project-relative member locations.

## Verification and lineage semantics

- `ArtifactVerification.status` is one of `verified`, `changed`, `missing`, `unsafe`, `incomplete`, or `unsupported`. A bad or unsupported manifest becomes a `DiscoveryIssue` instead of causing an unrelated publication to disappear or an automatic repair.
- The `descriptor` is a *claim* made from the producer's existing evidence; `verification` is a separate, current on-disk judgment. Both must be checked before a scientific handoff (IAW-08).
- For XML collections, the manifest's sibling table name and child-table naming conventions determine safe project-local members. Historical absolute `path` values cannot redirect file access. Recorded C5 SHA-256 values, C6 recipe/source/output membership and C6 event content identity are cross-checked. C5 null/empty/missing encoding and CSV/TSV header/row counts are also checked.
- `authoritative_lineage_verified=True` requires the existing C6 verifier to confirm both original sources and outputs, **after** all recorded source/output paths are confirmed to be safe and inside the same project. On relocation, the new project can still verify the unchanged collection files and preserve the same content identity, but old absolute paths no longer establish live verified lineage. It reports `authoritative_lineage_verified=False`; no external paths are followed.
- The descriptor's `lineage_state='recorded_unverified'` remains intentionally distinct from `authoritative_lineage_verified`. A recorded provenance file, even with a valid hash, does not prove original sources are currently available or unchanged.
- Typed XML snapshots are checked through the existing producer verifiers; their bounded or structural representations are not promoted into observed datasets.
- The experiment registry is opened only if the file exists using SQLite `mode=ro&immutable=1` and `PRAGMA query_only`. No `ExperimentStore(...)` construction. This immutable view may omit a concurrently uncheckpointed WAL: the report calls out that caveat rather than promising live transaction visibility. All registration/migration and DB optimization remain out of scope.
- No recovery checkpoint (`*.collection.checkpoint.json`) is a published artifact. Discovery never writes outputs, modifies manifests or scientific results, creates SQLite databases, follows symlinked member paths, performs remote access, or loads a whole large table into RAM.

## Acceptance fixture: four XML sources

When the four-source C5 export produces:

```text
analysis/data/xml_collection.csv
analysis/data/xml_collection.csv.collection.json
analysis/data/xml_collection.csv.provenance.json
analysis/data/xml_collection__NAME.csv   # if a separate child-table rule was selected
```

IAW-02 returns **one** `xml_collection` descriptor with those members. Each constituent is verified individually. The primary artifact is the collection manifest; the main table provides the aligned statistical records, but the original XML hierarchy **is not reconstructed from CSV headers**. Canonical source-path mapping belongs to IAW-04–06. The Artifact Browser and one-click Structural Uncertainty handoff belong to IAW-07–08.

## Local verification

```bash
PYTHONPATH=src python -m pytest -q tests/test_iaw01_internal_artifact_contract.py tests/test_iaw02_internal_artifact_discovery.py
```

All implementation work is confined to the **standalone** `~/cluster/ML_Lab` checkout. No `Project_Assistant_Host/modules/*` edits, external services or broad cache deletion.
