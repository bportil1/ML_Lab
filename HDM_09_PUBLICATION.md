# HDM-09 — Local hierarchical publication, import, and rebinding

## User workflow

1. Open a matrix, select a JSON-structured cell, navigate to the desired subtree(s), and **Extract selected subtrees**.
2. Use **Save extracted hierarchy**, **Save child DataMatrix**, or first preview/materialize an explicit selected projection and choose **Save selected projection**. Optionally choose CSV/TSV companion export (nested objects/arrays serialized as JSON text). Saving is an explicit user action.
3. Use **Load saved hierarchies** on the DataMatrix screen to see previously published items inside the active project. Select one to reopen; derived child/projection matrices show ordered rows and columns and allow nested cell inspection. The viewer never edits the original file.
4. For an explicit local import from another project, the owner must select an existing `bundle.hdm.json` file. Call `import_local_hierarchical_bundle(selected_file, project_root=...)` or use the signed-path import route. Imported origin statements are **informational, not independently authenticated**.

## Stored structure

Each explicit publication occupies a *new* directory inside the project output root (`analysis/data/derived/hdm-<unique-id>/` by default):

- `bundle.hdm.json` — portable, self-contained source extraction and optional fully materialized hierarchical DataMatrix. **Authoritative**.
- `manifest.json` — SHA-256 digest of the bundle file, portable content fingerprint, optional delimited file digest, type and format binding.
- `matrix.csv` or `matrix.tsv` — optional, explicitly scalarized human-readable companion (never the sole hierarchical source).

Writes use a private staging directory, file/manifest verification, and a single directory rename. A failure removes only that operation's staging files and never overwrites an existing publication. Project scope is enforced; symlinked publication directories, bundle files, and manifests are rejected. Publication requires reauthorization of the original source/cell/selection against its recorded revision, and rejects a stale or forged client-provided artifact. Already-saved artifacts remain independently navigable if the original file changes or disappears.

## APIs

- `publish_owned_hierarchical_selection(source_path, artifact, *, project_root, kind='extraction'|'child'|'projection', root_index=None, plan=None, header_mode='auto', companion_format=None, nested='reject')`: re-authorize and commit locally.
- `read_published_hierarchical_artifact(path, *, project_root)`: reload and verify from owner-managed project storage.
- `browse_published_hierarchical_artifact(path, payload, *, project_root)`: rebind read-only detached, child, or projection navigation. A saved projection may be reopened without requerying its original source.
- `list_published_hierarchical_artifacts(*, project_root)`: explicitly enumerate project-local published hierarchies; invalid entries are reported rather than silently discarded.
- `import_local_hierarchical_bundle(selected_file, *, project_root, companion_format=None, nested='reject')`: verify and copy a previously exported standalone `.hdm.json` file into the active project. The caller, not the bundle, owns file authorization.

Web routes use the existing signed-source-token boundary. The published-bundle route verifies that the selected file is a verified hierarchical publication **inside the active project**. No implicit global filesystem scans, external requests, Git operations, or PAH setup/synchronization changes occur.

## Compatibility and outstanding work

A stored hierarchical bundle is a **published project artifact**, but **not** automatically an ordinary scalar dataset or ML experiment selection. Its receipt states `published: true`, `registered: false`, `scalar_table_v1: false`. The DataMatrix browser can list and reopen it, and the typed rebind API can service later hierarchical consumers. Converting a typed hierarchical matrix into an ordinary scientific input requires a separate explicit, validated transformation; do not silently promote nested cells into statistical samples.

CSV/TSV companions encode absent as `\\A`, null as `\\N`, empty as `\\E`, and escape literal leading backslashes. They are not a faithful standalone import format. Use the `.hdm.json` for exact reimport. Existing XML collection export and scalar DataMatrix contracts are unchanged. High-volume streaming and direct experiment pipeline integration remain for HDM-11/12. Full Flask/PAH-host integration has not been verified by the offline tests.
