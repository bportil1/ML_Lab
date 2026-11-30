# IAW-04 — Compound XML collection analysis artifact

**Status:** Implementation of the read-only bundle contract. **Not** an automatic
Structural Uncertainty handoff or a statistical mapping implementation.
**Repository:** standalone ML_Lab only. This adds no database, migration, UI
replacement, new producer output, or rewrite of existing manifests/provenance.

## Purpose and scientific boundaries

A collection is **one logical internal artifact**, not three unrelated user
files. Its C5/C7 `*.csv.collection.json` or `*.tsv.collection.json` manifest,
verified main CSV/TSV, optional C5/C7 child tables and C6 event are resolved by
IAW-02 into one content-derived artifact identity. The ephemeral IAW-04 bundle
adds typed references to the original source inventory and reviewed C4
canonical field evidence. It never interprets a flattened header as a tree
path, assumes original XML files are independent observations, or associates
an XML structure node with an observed column by its display name.

`ml-lab.xml-collection-analysis-bundle@1` has seven independent sections:

| Section | Content / evidence |
|---|---|
| `artifact` | IAW-01 identity, producer schema, member roles and file checksums |
| `verification` | IAW-02 status and original C6 lineage verification verdict |
| `sources` | Original relative XML source IDs, recorded fingerprints, extraction row counts and optional source-inspection status |
| `observations` | Verified main/child tables, columns, null-encoding contract, row counts and distinct observation units |
| `structure` | Reviewed C4 record root and canonical fields plus optional verified original topology union |
| `provenance` | C6 event reference and explicitly qualified verification state |
| `capabilities` / `warnings` | Honest readiness, including missing complete topology and unavailable node-to-column mapping |

The manifest and C6 event are not changed. SQLite indexes are not created or
migrated. The resolver is read-only and creates no scientific results.

## Usage

```python
from ml_lab.artifacts import resolve_xml_collection_analysis_bundle

project_root = "/home/user/cluster/HSQA_DBN"  # replace with your actual project
reference = "analysis/data/xml_collection.csv.collection.json"

# Default: low-cost, verified observation references and producer-recorded C4
# canonical-field evidence. It is *not* a reconstructed XML hierarchy.
bundle = resolve_xml_collection_analysis_bundle(
    project_root, primary_path=reference
)
print(bundle.artifact["artifact_id"])
print(bundle.observations["main"]["row_count"])
print(bundle.structure["status"])  # not_inspected

# Optional: inspect exact original source files again, but ONLY if their old
# source-root location is still inside the current project root.
full = resolve_xml_collection_analysis_bundle(
    project_root, artifact_id=bundle.artifact["artifact_id"],
    inspect_sources=True,
)
print(full.structure["status"])  # verified_complete / verified_partial / recorded_fields_only
```

## Topology and partial records

The C4 recipe records selected canonical fields and a validated record-root
path, not the **complete original XML tree**. Source re-inspection is opt-in.
To produce an observed structural union:

1. Require a verified IAW-02 internal collection and all of its listed output
   members. A modified/missing dataset **blocks resolution**.
2. For each recorded XML source, resolve its path only if the original source
   root is safely inside the selected project. Reject symlink traversal and
   paths outside the project; **do not open remembered absolute source paths**.
3. Compare the source file SHA-256 with its C5/C6 recorded identity; run the
   existing safe XML structure inspector and verify the file again afterward.
4. Combine original canonical parser node IDs and attribute IDs, preserving
   parent-child topology, per-source presence, occurrence and optional/repeated
   evidence. Missing XML paths remain absent, never fabricated as zero values.
5. Mark topology `verified_complete` only if *all* recorded XML sources were
   verified and inspected. A partial union is `verified_partial`, not a full
   collection graph. With no accessible sources, report `recorded_fields_only`.

The `structure.topology` property is a verified source-union description when
available. The separate `structure.recorded_canonical_fields` property is
only producer-recorded C4 evidence and must never be displayed as a complete
structural graph by default. A relocated project may retain a fully verified
observation table while full source topology is unavailable. That is a valid
**partially capable** artifact, not evidence of an invalid table.

A publisher can also produce **child table rows** representing repeated or
nested XML observations. They are not silently joined into the main cohort.
The manifest's verified per-table row counts are retained; those are not
necessarily the number of XML files, record roots, or atomic repeated values.

## Handoff to subsequent patches

- **IAW-05:** Establish verified, exact canonical XML path → extracted column
  bindings from actual C4/C5 column identity metadata. Do not infer them here.
- **IAW-06:** Combine the verified topology and aligned observations for the
  HIA engine, with explicit observation-unit selection and row independence
  warnings. Do not compute MI, entropy, or conditional independence in IAW-04.
- **IAW-07/08:** Provide artifact browser and automatic navigation. IAW-04 is
  a Python resolver only; it does not change the UI.

### Existing output compatibility and local privacy

The bundle works on previously generated C5/C6/C7 XML collections. No
regeneration or conversion is required. Source-root verification is confined
to the selected local project. No external service, network operation,
repository checkout modification, project write or cache cleanup is performed.

## Focused acceptance

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_iaw01_internal_artifact_contract.py \
  tests/test_iaw02_internal_artifact_discovery.py \
  tests/test_iaw03_xml_collection_publication.py \
  tests/test_iaw04_xml_collection_bundle.py
```

Test cases include a four-XML heterogeneous collection, original hierarchy and
attribute identities, an absent path, a separate child table, modified output,
modified original source, missing XML files, relocation, symlinks, artifact-ID
selection, no column mapping, and no source-tree fabrication.
