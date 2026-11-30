# IAW-03 — Producer publication handoff (XML C5/C6/C7)

**Status:** implemented in standalone ML_Lab. **Prerequisites:** IAW-01 and IAW-02. No new database, persistent registry, manifests, caches, external import, or file migration.

## Ownership and publication semantics

XML C5 and C7 already publish the **main table, child tables, authoritative C6 event, and C5 materialization manifest** using their existing rollback/commit procedures. The manifest remains the only publication anchor. C6 checkpoints, C7 state files, parts and C5 previews are **not publications** and must not receive artifact IDs.

After a producer *successfully commits* its output, IAW-03 can resolve that exact output through the IAW-02 XML collection verifier and return a **read-only, transient receipt**. The receipt is returned in memory as `artifact_publication`; it is **not written into** the C5/C7 manifest or C6 provenance event. This preserves recorded hashes and the existing scientific/backup contracts. The receipt provides the same logical artifact ID and member set as IAW-02 discovery, and never creates or modifies `experiments.sqlite3` or `xml_catalog.sqlite3`.

The optional keyword `artifact_project_root=` on `materialize_xml_collection`, `materialize_xml_collection_scaled`, `resume_xml_collection_export`, and `regenerate_xml_collection` activates the receipt. Without it the functions keep their existing manifest response. The scaled regeneration path forwards the optional argument to its underlying producer. The PAH-hosted XML-C5 and C6 pages pass their actual project root and display the receipt; the C5/C7 command-line exporters support `--artifact-project-root` explicitly.

### Example

```python
from ml_lab.artifacts import inspect_xml_collection_publication
from ml_lab.data.xml_collection_export import materialize_xml_collection

manifest = materialize_xml_collection(
    reviewed_recipe, project_root / "analysis/data/xml_collection.csv",
    confirm=True, artifact_project_root=project_root,
)
receipt = manifest["artifact_publication"]
# receipt["status"] == "verified" only when the existing publication is verifiable.

# A later read never writes, and does not need to rerun extraction:
receipt = inspect_xml_collection_publication(
    project_root, project_root / "analysis/data/xml_collection.csv")
```

**Receipt schema:** `ml-lab.internal-artifact-publication@1`.

| Field | Meaning |
| --- | --- |
| `status` | `verified`, `needs_review`, `unpublished`, `unsafe`, `incomplete`, `unsupported`, `not_cataloged`, `not_project_local`, or `inspection_unavailable` |
| `artifact_id` | Stable content-derived identity, **only** when the collection manifest parses and resolves |
| `primary_path` | Canonical project-relative `.collection.json` manifest |
| `verification_status` | IAW-02's verified/changed/missing/etc. verdict |
| `member_paths` | All original files from the C5/C6 collection descriptor, not new records |
| `authoritative_lineage_verified` | True only after the original C6 source-and-output evidence is currently verifiable within the project; relocation or external original sources may leave this false |
| `checkpoints` | Current non-authoritative C5/C7 recovery-marker presence; does **not** override a separate previously valid manifest |
| `problems` | Human-readable verification/inspection findings |

### Safety, interrupted outputs and recovery

- A checkpoint-only export returns `unpublished` and **no artifact ID**. C7 interruptions retain source parts and resume capabilities; C5 interruptions retain their C6 replay intent. No repair, checkpoint deletion or replay is performed by the receipt.
- A changed/missing/unsafe table is not marked `verified` merely because a signed manifest exists. The UI shows reviewable failures; handoff to statistical consumers remains the responsibility of IAW-08.
- A previously valid committed collection can coexist with a checkpoint from a later failed overwrite attempt; its verified artifact and the independent checkpoint are both reported, not conflated.
- When an output is outside the selected project or outside the known internally generated artifact roots, the receipt does **not** register or adopt it. Arbitrary CSV/TSV files cannot be silently treated as ML_Lab-generated artifacts.
- The post-commit inspection is **non-transactional** and cannot undo a successful export. If its verifier fails unexpectedly, the result reports `inspection_unavailable` instead of raising a misleading export error. Re-run read-only inspection after resolving the verifier issue; do not repeat/overwrite the scientific export.
- No user-supplied path in an old provenance event is used as an external file resolver. IAW-02 still performs all member-path checks before reading data.

## Scope and next steps

IAW-03 deliberately adds **no new scientific fields or hierarchy inference**: C5/C7 manifests remain fully compatible, the original XML hierarchy still requires canonical structural mapping in IAW-04–06, and observation analysis remains manual until IAW-07/08. IAW-04 creates the logical structural+observation representation over the already discoverable collection. External dataset imports and backend database optimization remain deferred to their separate roadmap items.

## Reproducible validation

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_iaw01_internal_artifact_contract.py \
  tests/test_iaw02_internal_artifact_discovery.py \
  tests/test_iaw03_xml_collection_publication.py \
  tests/test_xml_collection_export.py \
  tests/test_xml_collection_provenance.py \
  tests/test_xml_collection_scale.py
```

All work stays within `~/cluster/ML_Lab` standalone source. Never apply patches inside the PAH host `modules/` directory.
