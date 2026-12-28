# STN-14 — Structured test network acceptance

## Controlled workflow

`tests/fixtures/stn14/acceptance.csv` contains nine synthetic records. It
includes repeated test IDs in different contexts, branching, a disconnected
test, a malformed cell, an empty list, an unidentified object and distinct
numeric and string IDs. It is an example of JSON embedded in CSV, with
explicit `children` nesting. It does not establish the structure of a real
user file.

The acceptance tests exercise the owner APIs from preview through identity,
relationship selection, network, statistics, exact subtrees, partial paths,
forks, attributes, graph projection, source selection, and checkpoint branching.
They also check TSV parity, sequence gaps, stale source rejection and source
immutability. The fixture has nine identified types, 18 identified occurrences,
10 nested edge occurrences, six distinct directed edges and four weak
components. One connected path in the type union has no matching source path.

## Run

From the repository root with the ML_Lab environment activated

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn*.py' -v
node --test tests/test_stn11_selection_bridge.mjs tests/test_stn14_workbench.mjs
```

The owner-only tests substitute the Shared snapshot validator. The
`WorkflowWithInstalledShared` tests repeat the workflow with the real
validator and exercise the Flask graph/checkpoint routes when available.
A skip means that integration has not been verified in that environment.
The JavaScript workbench test uses a simulated DOM.

## Live acceptance

With the installed ML_Lab UI and a compatible PAH_Shared, open the fixture
through the matrix workspace. Select `test_instances`, choose relationship
rules, and select the nested `children` rule. Build the dataset network.

1. Check the type and edge counts against the values above. Inspect a
   disconnected type and switch the frequency indicator.
2. Inspect A → B and verify its occurrences are in records r1, r2 and r6.
   Inspect B's contexts and confirm that A and X both occur as parents.
3. Open the A-rooted three-node subtree. Highlight its second occurrence
   and verify it is in r6. Inspect the A fork in r2 and check that only
   its matching nodes and links are highlighted.
4. Select a source cell in the matrix with synchronization enabled. Check
   the occurrence graph and use **Select in matrix** from a graph node.
5. Save a named checkpoint, restore it from the Artifact Workbench, and
   save an unlinked branch. Verify the parent history and that the selected
   file and operation input remain unchanged.
6. Use a disposable copy to change the source after saving a checkpoint.
   Verify the old checkpoint cannot be restored against the changed source.
   Reopen the changed file explicitly before starting a new workflow.

The source remains unchanged during normal inspection. The live checks require
a working browser, the installed Shared renderer and the full UI dependencies.
The automated owner tests alone do not establish browser acceptance or
performance on the user's actual data.
