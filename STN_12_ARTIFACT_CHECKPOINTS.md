# STN-12 — Structured test network checkpoints

The matrix's embedded-test network now offers **Checkpoints** after a network
is built. Save a named root or choose an existing checkpoint as its parent.
Restore verifies the source and replays the recorded relationship rules. Change
the rules and build again to create a branch from the restored checkpoint.
The Artifact Workbench can inspect checkpoint history and open the network.
The Internal Artifact Browser can also open a verified publication.

## Storage and boundaries

A checkpoint is a small, immutable JSON recipe under
`artifacts/structured_test_network/`. It records the source identity and
revision, column, relationship rules, parent and its checksum, graph identity,
summary and network digest. The existing project workbench registry stores
the branch links. No source rows or full graph copies are saved with it.
Saving and inspecting do not change the selected file, bound operation input,
active dataset or working matrix. Opening a checkpoint is explicit.

The source must be inside the project and remain at its original path with
the same revision. A changed or missing source, modified checkpoint, changed
immediate parent, or different replay digest prevents restoration. The source
identity currently includes the absolute path, so moving a project requires
rebuilding checkpoints against the new location. Integrity checks do not
establish that the selected relationships are scientifically valid.

## Resource use

Checkpoint files grow with the recipe, not with the number of source rows.
Saving and restoring still load the source and compute the network using the
existing in-memory implementation. The digest is streamed to avoid an
additional full serialized graph copy. Large datasets can therefore still
require substantial RAM and processing time. No background computation or
automatic checkpoint is started by this patch.

## Validation

Run `PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn*.py' -q`
and `node --test tests/test_stn11_selection_bridge.mjs`. The Flask route
acceptance test runs when the UI extra is installed. Browser interaction and
large-dataset performance require local verification.
