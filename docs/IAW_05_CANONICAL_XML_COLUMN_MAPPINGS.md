# IAW-05 — Canonical XML path ↔ observation-column evidence

**Repository:** standalone ML_Lab. **Status:** source implementation and regression
acceptance. **No UI redesign, HIA execution, database changes, external-data intake,
re-extraction requirement, or rewrite of previously published collection files.**

## Why the C4 recipe alone is insufficient

C4 records selected canonical XML field IDs and null provenance, whereas C5/C7
produce human-friendly output headers that may differ by XML namespace prefix,
field-name collision suffixes, repeated-field strategy, and dynamic pivot keys.
The result of matching a column to a structural node by its CSV header is not
scientifically verifiable. An XML field and an *extracted observation column*
are different identities. A structural parent/child edge is also not a claim
that the corresponding observations are independent or statistically dependent.

## Producer-recorded lineage in new collections

C5 and checkpointed C7 already maintain an exact column-registration table.
This sprint adds `ml-lab.xml-collection-column-lineage@1` as a **descriptive
field inside the final collection manifest**, using those resolved identities.
The payload records, for the main and each child table:

- final output column name (already resolved for display aliases);
- canonical C4 source field IDs and canonical element paths;
- extraction strategy (`direct`, `join`, `separate_table`, `count`, `pivot`,
  `explode_rows`, etc.);
- repeated-branch canonical path, if applicable;
- child `__parent_record` link as lineage only (never a measured field).

C6 now commits the lineage payload's canonical JSON digest in its provenance
event as `column_lineage_sha256`. IAW-02 compares the hash during collection
verification. Old C6 events without this field remain valid **only** when
their manifests also lack the new lineage. A changed lineage is refused rather
than silently relabeled. The C6 event ID covers the hash field; source and
output identities stay in the original C6 event contract.

This adds a member inside the *existing*, newly published manifest; it does
not create a new artifact type, catalog DB or sidecar. Existing C5/C7 files
are not modified by installation of the patch.

## Read-only resolver

`resolve_xml_collection_column_mappings(project_root, primary_path=..., inspect_sources=False)`
returns `ml-lab.xml-collection-observation-mappings@1` with:

- a single IAW-02/04 verified artifact identity;
- exact `table_path`, table role and table name, final output column, and
  original canonical `field_ids` and `node_ids`;
- value-reduction/row-shaping strategy, missingness provenance column,
  and clearly labeled observation semantics;
- output columns or C4 fields without a proven mapping;
- proof origin (`producer_recorded`, `legacy_verified_source_replay`, or unavailable);
- a separate status of original topology inspection, **not** conflated with
  the existence of the recorded canonical field identity.

Example:

```python
from ml_lab.artifacts import resolve_xml_collection_column_mappings

mapping = resolve_xml_collection_column_mappings(
    project_root,
    primary_path="analysis/data/xml_collection.csv.collection.json",
    inspect_sources=True,
)
for item in mapping.mappings:
    print(item["table_path"], item["column"], item["node_ids"], item["strategy"])
```

The resolver does not read observation values or perform MI, CMI, entropy,
correlation, variance, conditional independence, or HIA-level inference.
It does not auto-attach source topology when original XML is missing.
IAW-06 will join this mapping with selected observation units and HIA scopes.

## Legacy collections already on disk

A manifest **without** column lineage stays usable as an observation artifact.
It is *not* automatically assigned canonical node-to-column bindings:

- Default: `mapping_unavailable` with an exact list of unmapped output columns.
- With `inspect_sources=True`: accept mappings only after all original project-local
  XML sources pass recorded SHA-256 checks, a bounded complete replay of the
  existing producer's column-registration logic succeeds, and **every output
  header** matches the published main/child tables exactly. The replay does
  not rewrite any files.
- Fail closed for absent, relocated, stale, symlinked, dynamic pivot, too-large
  (>200 record roots per source), truncated or ambiguous legacy replays. Those
  continue to be valid *observation* collections; only automatic canonical
  mapping is unavailable. Regenerate as a **new** output only if the user
  needs the new producer-persisted mappings.

This makes no heuristic use of CSV column names or ancestor-looking prefixes.
Existing 4-source C5 records with original sources still inside the project
can be reconciled without a destructive migration.

## Observation semantics and safeguards

| Strategy | Mapped? | Atomic auto-binding? | Reason |
|---|---|---|---|
| `direct` | Yes | Candidate | One original scalar candidate per main record |
| `separate_table` | Yes | Not yet | Child observation unit can include nested/list values |
| `first`, `last`, `aggregate`, `join` | Yes | No | Reduced/transformed repeated occurrences |
| `count`, `keep_nested`, `pivot` | Yes | No | Derived or composite semantics |
| `explode_rows` | Yes | No | Multiple rows may descend from one original record |
| Child `__parent_record` | Link only | No | Cross-table lineage, not a measured variable |

“Candidate” does **not** mean that rows are statistically independent or
that the estimator may run without explicit support/typing checks.
`__source_file`, `__source_row`, and `Comments` are provenance, not observed
XML field variables. `Comments` retains per-column missingness reason tags
(`path_absent`, `attribute_absent`, `explicit_xsi_nil`, unresolved), which must
be consumed through the existing null-aware table decoder.

## Tests and no-mutation guarantee

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_iaw01_internal_artifact_contract.py \
  tests/test_iaw02_internal_artifact_discovery.py \
  tests/test_iaw03_xml_collection_publication.py \
  tests/test_iaw04_xml_collection_bundle.py \
  tests/test_iaw05_xml_column_mappings.py
```

Regression cases include C5/C7 export identity, source collection variation,
attributes and namespace-qualified text, missing fields, reduced and child
observations, a relocated collection, legacy reconciliation, changed table
hashes, and provenance-bound lineage metadata.

## Next: IAW-06

Make source nodes and explicit table observation units usable together in
Structural Uncertainty/HIA without silent joins, row independence assumptions,
or invented structural node identities. The artifact browser and automatic
handoff remain IAW-07/08. External-data ingestion and database performance
optimization remain separately deferred.
