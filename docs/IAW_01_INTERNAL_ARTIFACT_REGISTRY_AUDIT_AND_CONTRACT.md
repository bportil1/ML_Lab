# IAW-01 — Internal artifact identity, validation, and ownership audit

Status: **contract implemented; discovery, registration, UI and migrations not implemented**.
Baseline: `ML_Lab-main(8).zip` supplied November 30, 2026. No database schema, file writers, project content, or PAH integration changed in this patch.

## Existing mechanisms and actual responsibilities

| Owner | Existing implementation | Current authority | Limitations relevant to handoff |
| --- | --- | --- | --- |
| Experiment Store | `experiments/store.py`, `experiments/artifacts.py`; `analysis/ml_lab/experiments.sqlite3` | Run identity, experiment revisions, run-linked file references, recorded SHA-256, declared source-artifact IDs | It is **not** a project-wide catalog of every XML materialization. Constructing an `ExperimentStore` may initialize/migrate its database; do not do so during read-only discovery. |
| Typed XML artifact store | `data/xml_typed_artifacts.py`, `data/xml_typed_materialize.py` | Existing content-addressed previews and complete JSONL materializations in `artifacts/xml_typed_*` | A typed XML representation is **not** automatically an aligned observation dataset. |
| Typed XML catalog | `data/xml_catalog_index.py`; `analysis/ml_lab/xml_catalog.sqlite3` | Rebuildable lookup of the typed-XML artifacts only | `rebuild_xml_catalog()` writes an index; catalog contents are not authoritative and do not include C5 XML collections. |
| XML collection C4–C7 | `data/xml_collection_export.py`, `data/xml_collection_provenance.py`, `data/xml_collection_scale.py` | C5 `*.csv.collection.json` or `*.tsv.collection.json` describes a main table and child tables. C6 `*.provenance.json` records authoritative source-to-output lineage. C7 checkpoints are recovery *intent*, not published artifacts. | A manifest's original absolute output paths are **descriptive**; an archive relocated to another project must resolve its verified sibling files securely. Raw XML structures and column mappings are not yet grouped into one selectable logical artifact. |
| Derived tabular datasets | `data/provenance.py` and `experiments/datasets.py` | Dataset/reference checksums, transformation-event sidecars, source lineage | Not all CSVs carry provenance; a nearby file is not evidence that an artifact was produced by ML_Lab. |
| Structural Uncertainty / HIA | `ui/structured_source_intake.py`, `structured/bindings.py`, `structured/hierarchical_*` | Explicit source fingerprints, aligned observation units, node-to-variable binding plans, source-revision-checked scientific reports | A C5 collection currently opens as verified aligned table/column topology, not automatically as the original XML hierarchy. HIA analysis results are not yet registered in a common internal artifact catalog. |

## New contract: `ml-lab.internal-artifact-descriptor@1`

Implementation: `src/ml_lab/artifacts/contracts.py` (standard library only).

- A descriptor is a **read-only claim** that ML_Lab produced a logical artifact, not proof that the files exist or remain unchanged. It has one content anchor (`primary_path`), a list of project-relative files with exact hashes/sizes and roles, producer schema, observation classification, and distinct lineage classification.
- Identity `internal:sha256:…` is computed from the **producer kind, producer schema, and anchor content SHA-256**. It is independent of the absolute project root and path. For identical bytes from two publications this represents a *content identity*, not a unique run, publication event, or experiment registry UUID. The original experiment artifact IDs continue to exist. A changed manifest acquires a different content identity.
- Lineage statuses: `unrecorded`, `descriptive`, `recorded_unverified`. The presence of an event path or event ID **never** means authoritative provenance was verified. The future resolver must invoke the existing C6 verifier and report its own separate `ArtifactVerification` result.
- Observation classifications: `aligned_records`, `structural_only`, `result_only`, `unknown`. This classification is a statement about intended data use, **not** a claim of statistical support or independence. For XML collection artifacts, both their `*.collection.json` manifest and sibling main CSV/TSV are required; optional child tables and C6 provenance remain separate roles.
- Descriptor paths must be canonical **project-relative** POSIX paths. Absolute and traversal paths are rejected. The IAW-02 resolver must additionally reject symlinked path components and verify the complete file set on disk; the descriptor does not read or follow files.
- `ArtifactVerification` is a separate result shape with explicit statuses (`unverified`, `verified`, `changed`, `missing`, `unsafe`, `incomplete`, `unsupported`) and a separate authoritative-lineage-verified flag. IAW-01 does not produce successful verification results.
- Only `ml_lab_generated` is accepted in this version. An external import must use an explicitly distinct origin and approval contract in the **deferred long-term** initiative.

### Lifecycle / authority boundaries

1. **Extraction preview or checkpoint**: not a published collection. No registration based on a C6 checkpoint alone.
2. **Completed publication**: producer publishes all files and manifest under its existing atomic/rollback contract; metadata is still **unverified until reopened**.
3. **Discovery** (IAW-02): find known manifest types without rewriting source files or eagerly opening/creating database catalogs.
4. **Verification** (IAW-02): verify project boundaries, file presence, bytes, producer schema and, where available, authoritative C6 lineage. Report incomplete/changed/unsafe separately; never silently repair or reinterpret them.
5. **Registration/handoff** (IAW-03 onward): catalog may cache verified descriptors and cross-file associations; catalog indexes are rebuildable derivatives, not source-of-truth scientific artifacts.
6. **Change or relocation**: compare content identity, verify exact sibling files and handle stale/recovery states explicitly; relocation must never cause an unverified manifest absolute path to be followed.

### First end-to-end acceptance fixture

For the example `analysis/data/xml_collection.csv.collection.json` produced from four XML sources, the future IAW-02 resolver should discover **one** logical collection with `manifest`, `main_dataset`, optional `child_dataset` and `provenance` roles. The user should not choose these constituent files individually. It must verify the table and provenance, preserve the complete XML source/field metadata, and report the difference between four source files and the actual number of aligned observation rows. IAW-04 through IAW-06 will connect canonical XML structural paths to these aligned columns and child-table relationships—**never infer XML hierarchy from CSV header text**.

## Sprint dependency map

- **IAW-02**: read-only discovery, secure project-relative resolution and explicit full-file verification. Legacy C5/C6 and typed XML recognized; no new DB.
- **IAW-03**: hook successful internal producer publication into the logical catalog; recovery/checkpoint state remains separate.
- **IAW-04–06**: one collection artifact, canonical XML path mapping to columns and children, and HIA graph-to-observation linkage.
- **IAW-07–09**: browse artifacts, one-click Structural Uncertainty handoff, versioned HIA analysis outputs.
- **IAW-10–12**: broaden internal producer coverage, recovery and hosting acceptance.
- **IAO-01–03 (after IAW-12)**: benchmark before optimizing indexes, cache, or database schemas. No new database authorized at this stage.
- **External dataset ingestion**: deferred long-term roadmap; **no implementation, automatic inference or normalization in this sprint**.

## Local regression

```bash
PYTHONPATH=src python -m pytest -q tests/test_iaw01_internal_artifact_contract.py
```

Source repositories stay standalone. In particular, **do not** edit or patch `Project_Assistant_Host/modules/`.
