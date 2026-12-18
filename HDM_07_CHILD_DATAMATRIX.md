# HDM-07 — ML_Lab child DataMatrix bridge

**Status:** Local HDM-07 implementation. No live PAH/Flask acceptance has been claimed.

The existing HDM-06 **Extract selected subtrees** action still returns an independent, in-memory integrity-checked artifact. When an extracted root contains object records, the ML_Lab working matrix displays a new **Child DataMatrix (temporary)** below the detached hierarchy. It first requests a `read_only_window` projection and displays record labels and typed, presence-aware cells. **Materialize complete child DataMatrix** explicitly requests all rows; the result remains a temporary in-memory working matrix, never a registered project dataset. **Inspect** on any present cell opens another nested hierarchical browser using its derived matrix identity; `attribute6` can still be navigated into its children. Nothing overwrites the parent matrix or alters existing editor actions.

The existing signed source path is used for the original extraction; subsequent child operations are performed entirely from the verified detached extraction artifact (no source reauthorization, filesystem access or implicit network communication). The existing `/data/source/<token>/matrix/hierarchy` endpoint now additionally supports:

- `mode=child_preview`, `artifact`, `root_index`, `offset`, `limit` — page of typed child rows and source-wide columns.
- `mode=child_materialize`, `artifact`, `root_index` — explicit complete in-memory child matrix.
- `mode=child_browse`, `artifact`, `root_index`, `row_segment`, `column_key`, `browse` — independently verify the exact row/column and open/navigate its structured cell. `browse` uses the same `open`, `children`, `table`, `raw` payload shapes as HDM-04, with source/row/column identities supplied by the child matrix.

Tested offline with the four `eop0`–`eop3` record example, sparse fields, `null`, empty string, nested arrays, unusually precise numeric lexemes and invalid references. Persisting derived matrices, selective projections, and downstream dataset registration are separate roadmap sprints.
