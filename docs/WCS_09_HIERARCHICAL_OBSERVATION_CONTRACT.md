# WCS-09 — Canonical hierarchical observation and relational contracts

## Scope

`ml_lab.structured.HierarchicalDataset` extends (rather than changes the wire
schema of) `StructuredObject@1` with a storage-independent, immutable
`ml-lab.hierarchical-dataset@1` envelope. The original structure is a validated
`StructuredObject` with no observation rows. Topology retains its declared
kind, edges, node identifiers and provenance: a graph is not turned into a tree.
Containment of observation populations is a separate explicit acyclic forest.
No file parser, new database, statistical estimator, UI route or implicit join
is introduced here. WCS-10 supplies recursive producer identities and WCS-11
supplies verified loading and population selection.

## Envelope

- `schema`: `ml-lab.hierarchical-dataset@1`.
- `structure`: topology-only StructuredObject. Grouping and observed nodes
  are distinguished by the actual population binding inventory, not by an
  assumed graph node kind. An observed node may also have children.
- `populations`: ordered array of population descriptors.
- `provenance`: domain-neutral JSON evidence, preserved verbatim.
- `legacy_object_id`: optional, only for lossless single-population migration.
  Its projected original source must match the stored source fingerprint.

A population has `population_id`, `anchor_node_id` (nullable for unanchored
populations), `observation_unit` (existing StructuredObject units), `variables`
(exact column identities), `bindings` (existing VariableBinding declarations),
`parent`, `coverage`, `records` and `provenance`. Bindings may cover a subset
of declared columns. Unmapped variables remain explicitly unbound; no
mapping is inferred. Binding identities are checked against actual topology
nodes and declared population columns. Source authenticity and correctness of
a declared relationship must be established by the producer or ingest adapter;
this contract cannot authenticate a caller's assertions or verify files.

`parent` is null for a root, otherwise:

```json
{"population_id":"systems","min_children":0,"max_children":null}
```

`null` maximum means no declared schema cardinality bound. A maximum of one
represents an optional one-to-one relationship. Declared minimum is enforced
only where coverage is complete; declared maximum applies to all observed
records. These are domain constraints, not processing ceilings. Anchors refer
to actual topology nodes; population containment is declared independently of
source graph edges. Multiple sibling tables may attach to one parent, and
multiple populations may share a structural anchor.

Each record has `observation_id`, `parent_record_id` (null only for a root),
`values` and optional `source_ref`, `lineage`, `metadata`. Identity is scoped
by `(population_id, observation_id)`. Parent references are resolved only in
the declared immediate parent population. Producers must assign stable
record/occurrence IDs; the contract does not generate them from output row
positions. Empty variable sets support occurrence-only records; otherwise all
rows contain exactly the declared variable IDs with explicit cell states.
Existing cell states and occurrence/null provenance are retained, including
missing, explicit null, unknown, empty, present and multiple. No zero filling.

Coverage example:

```json
{"default":"unknown","by_parent":{"p1":"complete","p2":"missing"}}
```

The default applies to each known parent record; per-parent declarations
override it. `complete` means the adapter declares all children represented;
`unknown` may have partial observed records; `missing` means no child records
are available for that parent. A missing state with observed records is
inconsistent. Root populations cannot have per-parent overrides. The
`child_support` method returns observed count and an exact count only when
coverage is complete. A complete zero is not equivalent to an unknown or
missing count. A parent's absence from the observed population is not evidence
of zero children. Coverage declarations are not independently authenticated.

## Compatibility and use

```python
from ml_lab.structured import HierarchicalDataset, VariableBinding, bind_observations

# `source` is an existing validated StructuredObject. `bindings` are supplied
# by an adapter, not guessed from names.
dataset = HierarchicalDataset.from_structured_object(source, bindings=bindings)
assert dataset.to_structured_object().to_json() == source.to_json()
reopened = HierarchicalDataset.from_json(dataset.to_json())
assert reopened.digest == dataset.digest

# Explicit single-population analysis only (when that population has bindings).
view = dataset.population_source('legacy')
plan = dataset.binding_plan('legacy')
result = bind_observations(view, plan)
```

The legacy source object ID, topology, observations, metadata and provenance
round-trip exactly. Coverage defaults to unknown; missing child populations
are not fabricated. Legacy conversion is not a replacement for resolving the
original XML publication. Multi-population datasets cannot be silently
converted back to one StructuredObject. `population_source` constructs an
explicit single-population view of the full topology with population-scoped
record references and a dataset fingerprint in provenance. A binding plan
is pinned to that specific view; stale plans for another population fail.
Occurrence-only populations are inspectable but cannot be projected as
statistical observations with no variables. No independence assumption is
made. Cross-population estimation and weighting belong to WCS-14.

## Integrity and scale

Validation rejects duplicate IDs, dangling parent references, invalid
cardinalities, cycles in population containment (even empty populations),
unknown/duplicate bindings, malformed cell states, unknown coverage keys,
conflicting coverage and records, duplicate JSON keys and invalid JSON values.
The logical digest is SHA-256 of canonical JSON including order, source
structure, records, mappings, relations and provenance. It is a content
fingerprint, not an authenticity signature. The inherited 128-level JSON
clone ceiling is removed; cyclic input is still rejected. Population topology
validation uses an iterative traversal and no fixed depth or count ceiling.
Standard Python serialization, memory and execution resources remain finite.
The contract is currently in-memory; `child_support` scans the selected
population rather than introducing a persistent index ahead of optimization.

## Validation and acceptance

Run `PYTHONPATH=src python -m pytest -q tests/test_wcs09_relational_contract.py`.
The tests cover legacy migration with actual WCS-08 and IAW-06 sources,
parent/child/grandchild and unequal sibling populations, all coverage states,
invalid references and cardinalities, original graph/forest retention, a
1,201-population chain, and deeply nested JSON metadata. Flask/host acceptance
is not established by these headless tests. WCS-10 and WCS-11 must still
publish and ingest actual related files before the Gate C workflow is accepted.
