# IAW-06 — Verified original XML hierarchy + aligned observation handoff

**Repository:** standalone `ML_Lab`. **Status:** read-only service-layer implementation and scientific regressions. No UI controls, persisted artifacts, schema migration, external ingestion, or existing data modifications are included. The artifact browser and one-click handoff remain IAW-07/08.

## Problem and evidence boundaries

An XML collection has two **different** data views:

1. **Original source topology** from IAW-04's checksum-verified union of the original XML files. This includes original canonical element/attribute IDs, structural parents, optional fields and source occurrence counts. The flattened CSV must never be parsed for hierarchy.
2. **Aligned main-table records** from its verified, producer-published C5/C7 CSV/TSV, with null-aware encoding and the `Comments` provenance column. These are not the original XML nodes and do not establish sample independence.

IAW-05 supplies the **producer-certified column ↔ original node** mapping. IAW-06 constructs a source-pinned `StructuredObject`, HIA-02 `HierarchyIndex`, SU-05 `ObservationBindingPlan` and bound observations, where evidence is sufficient. No duplicate data storage, extra registry, statistical estimation, implicit child-table join, or conditional-independence assumption is introduced.

## Public interface

```python
from ml_lab.artifacts import resolve_xml_collection_hia_bridge
from ml_lab.structured.hierarchical_contracts import HierarchicalScope

view = resolve_xml_collection_hia_bridge(
    project_root,
    primary_path='analysis/data/xml_collection.csv.collection.json',
)
print(view.to_dict())  # concise, JSON-safe summary; no row dump
if view.hierarchy is not None:
    selected = view.inspect_scope(HierarchicalScope('level', level=2))
    print(selected['node_ids'], selected['mapped_variable_ids'])

# Explicitly obtain the structure without materializing observations:
structure_only = resolve_xml_collection_hia_bridge(
    project_root, primary_path='analysis/data/xml_collection.csv.collection.json',
    include_observations=False,
)
```

`view.source` is an immutable domain-neutral structured object, `view.hierarchy` provides level, ancestor/descendant and branch identity, and `view.binding` is a source-pinned SU-05 result. Those existing HIA estimators may be invoked separately when the user supplies a legitimate estimator configuration and the aligned sample cohort is sufficient. `inspect_scope` only checks scope membership/metric eligibility; it computes no entropy, MI, CMI, correlation or variance.

The bridge re-resolves the artifact and its column lineage, verifies the original XML sources inside the project, refuses symlinks, and reads the main table through a no-follow file descriptor whose bytes must match the published SHA-256. It performs **no writes**, repairs or file discovery from guessed filenames.

## Accepted automatic bindings

**Eligible by default:** main-table `direct` strategy, exactly one certified canonical field, exactly one original node, a unique output column for that node, and no repeated original element below the declared record root. Source-record IDs must be unique in the main table. Original XML text values stay text; numeric interpretation and discretization are not inferred from labels or string shapes.

**Excluded from automatic scientific binding:** child-table rows, `__parent_record`, metadata columns, aggregate/join/first/last/count/pivot/keep_nested strategies, exploded main records, repeated original subrecord branches, multiple columns targeting one node, merged node identities, columns without producer/legacy verified lineage and any source with incomplete original topology. Exclusions include exact column/node identities and reasons. The whole structural graph remains navigable in `structure_only`, `no_atomic_bindings`, `row_shaping_requires_policy`, and `no_observations` states.

Child-table rows are a distinct observation population. Preserving their table identities does **not** authorize their statistical aggregation into parent records. That decision belongs to an explicit later observation-unit policy, not a silent join.

`Comments` reasons are translated into SU/HIA cell statuses, retaining their original reason:

| XML reason | HIA cell status |
|---|---|
| `path_absent`, `attribute_absent` | `missing` |
| `explicit_xsi_nil` | `explicit_null` |
| `unresolved_null` | `unknown` |
| encoded empty string | `empty` |
| present text, including escaped literal `\\N` | `present` |

Every aligned row retains source-file and source-row provenance. Observation IDs are based on exact main-table row order, avoiding accidental ID collisions. A record-root repeated across records **is** an observation-unit declaration, but repetition *below* it is not an atomic scalar. Neither source edges nor C6 provenance establish stochastic independence or causality.

## Scientific and lifecycle statuses

- `ready`: verified complete original topology and at least one SU-05 bound main column with aligned rows.
- `structure_only`: caller explicitly declined loading observations.
- `topology_unavailable`: source XML union is incomplete, moved, missing or changed; the verified observation artifact remains identified, but no invented structural depth is returned.
- `no_atomic_bindings`: complete original hierarchy, but no certified direct scalar main column.
- `row_shaping_requires_policy`: producer declared exploded main rows; no automatic binding.
- `repeated_main_records`: repeated source-record identities indicate sample-row inflation; no automatic binding.
- `no_observations`: no aligned main rows available for eligible bindings.

A valid collection with four aligned XML records may still have too little statistical support for many entropy/CMI estimates. This bridge does not relax the estimators' scientific support constraints or solve cross-source sampling dependence. Verified integrity, observation alignment and statistical independence are separate statements.

## Example tests

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_iaw01_internal_artifact_contract.py \
  tests/test_iaw02_internal_artifact_discovery.py \
  tests/test_iaw03_xml_collection_publication.py \
  tests/test_iaw04_xml_collection_bundle.py \
  tests/test_iaw05_xml_column_mappings.py \
  tests/test_iaw06_xml_hia_bridge.py
```

Coverage includes a real four-source C5/C7 XML collection with absent nested subfields, original tree/forest level identities, attribute and namespace IDs, direct main binding, legacy verified-source replay, child-table separation, producer-declared exploded main rows, missing or relocated original XML, changed tables, XML null reasons, read-only operation, and a structural union with more than 5,000 nodes.

**Next:** IAW-07 adds a Data-tab artifact browser, IAW-08 wires a verified artifact selection into the existing Structural Uncertainty UI. External dataset intake and database performance work are deferred independently.
