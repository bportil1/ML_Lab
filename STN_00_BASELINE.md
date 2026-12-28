# STN-00 — Structured test network baseline

## Scope

The target is a CSV/TSV matrix whose selected cell contains a structured
collection of test instances. An `@ID` identifies a test **type**. Each
occurrence retains its source record, cell, position, attributes and context.
Different records may use the same type in different or identical contexts.

The eventual view combines test types across records, including disconnected
components. Exact observed sequences and subtrees must remain traceable to
their original occurrences. Joining on type alone can create paths that never
occurred. A displayed union path is not evidence of an observed sequence.

This patch records the baseline and adds local probes. It does not yet add
ingestion, a network view, or a new interpretation of list order.

## Reusable components

| Component | Existing responsibility | STN use |
| --- | --- | --- |
| `data.matrix_owner.resolve_matrix_source` | Complete source-bound CSV/TSV snapshot, row and column IDs, revision checks | Select and pin the source and column |
| `data.hierarchical_intake.inspect_owned_structured_cell` | Explicit strict JSON parsing of one selected cell, source binding and diagnostics | Reuse parsing and error distinctions |
| `data.hierarchical_view.browse_owned_structured_cell` | Page children and inspect a selected source path | Reuse source tracing and per-cell inspection |
| `data.hierarchical_extraction` and `data.hierarchical_publication` | Detached extraction and explicit publication | Reuse artifact ownership and publication boundaries |
| `structured.adapters.json_data.JSONAdapter` | JSON containment tree with JSON Pointer IDs and array positions | Reuse structural parsing concepts; pointers are local to a document |
| `structured.hierarchical_index.build_hierarchy_index` | Direct adjacency, depth and on-demand traversal of verified topology | Reuse traversal where the topology fits |
| `structured.descriptive.describe_collection` | Counts identities and distinct-object presence when identity selectors are supplied | Reuse counting semantics after projecting test occurrences |
| `structured.descriptive.describe_structure` | Describes one graph's size, degree and hierarchy | Reuse structural summaries where applicable |
| `ui.structured_graph_view` and PAH_Shared graph view | Graph presentation and shared renderer | Reuse presentation infrastructure for the combined and occurrence views |

Paths in this table are relative to `ml_lab` under `src`. The source owner
and shared contracts remain responsible for their own validation.

## Gaps

* JSON Pointer IDs identify positions within a document. The same pointer in
  two cells can carry different test types. They cannot be used as global
  `@ID` identities.
* JSON containment includes property and array nodes. It does not directly
  represent test-to-test transitions. Determine transitions from the actual
  source encoding in STN-03. Do not infer them from the spelling of `@ID`.
* The existing per-cell inspector does not build a combined test-type network
  across the selected column.
* Existing collection counts need explicit identity selectors. They do not
  automatically extract `@ID` from JSON properties or count ordered paths and
  branching subtrees.
* Existing hierarchical information analysis requires explicit observation
  bindings. A source edge alone does not establish statistical dependence.
* The existing matrix owner reads the complete file and the JSON inspector
  parses a cell in memory. No bounded-memory guarantee has been established
  for the proposed whole-column network. Measure this in STN-13.
* The graph view supports shared rendering. Cross-record highlighting, exact
  subtree matching, and frequency encodings need an STN-specific projection.

## Fixture and evidence

`tests/fixtures/stn00/embedded_test_records.csv` is a synthetic example with
four records, repeated test types, differing attributes, a disconnected
component, and a repeated type in one branch. Its `children` field illustrates
one explicit nesting format. It is not a declaration of the user's actual
source format or a rule for interpreting flat lists.

The STN-00 tests exercise the existing JSON adapter and hierarchy index.
They demonstrate that containment nodes and test types are distinct, that
pointers are cell-local, and that repeated occurrences remain distinct.
They also verify that the source fixture is unchanged.

Run locally from the repository root.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn00*.py' -v
```

## Remaining patches

| Patch | Deliverable |
| --- | --- |
| STN-01 | Select a structured test column and preview parsed cells |
| STN-02 | Preserve test type and occurrence identities separately |
| STN-03 | Extract source-defined test relationships and provenance |
| STN-04 | Combine types across records, retaining disconnected components |
| STN-05 | Count occurrences and distinct-record prevalence |
| STN-06 | Identify observed sequences and complete subtrees |
| STN-07 | Discover recurring partial subtrees and branching patterns |
| STN-08 | Profile attributes by test type and context |
| STN-09 | Display the complete network with frequency indicators |
| STN-10 | Select subtrees and highlight actual matching occurrences |
| STN-11 | Synchronize the matrix and network selections |
| STN-12 | Integrate artifacts and checkpoints |
| STN-13 | Measure memory and processing time on large inputs |
| STN-14 | Validate the complete workflow with controlled fixtures |

STN-00 is complete for this baseline. Later patches remain pending. No
production behavior changes in this patch.

## Follow-up status

STN-01 through STN-14 are delivered as incremental patches. See
`STN_13_PERFORMANCE_MEASUREMENT.md` for measured limitations and
`STN_14_ACCEPTANCE.md` for controlled tests and remaining live acceptance
checks. Installed Shared and browser acceptance require the target environment.
