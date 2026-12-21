# HDM-11 — XML hierarchical owner-backed scale and workflow integration

HDM-11 adds `ml_lab.data.xml_linked_index` and an incremental verified table iterator, reusing existing HDM-09/10 formats and source-authorized routes. No automatic remote communication, source XML reads, scientific registration, or project publication occurs during browsing.

## Read workflow

1. The project-authorized XML collection manifest is checked against the original C6 producer event. Only declared local sibling tables are accessed.
2. The owner verifies each table's SHA-256 and schema, decodes rows incrementally into a temporary local SQLite occurrence index, then validates original occurrence IDs, immediate parent IDs, output-row identities, source-file matching and null reasons.
3. An index is cached within the current ML_Lab process, **keyed by the exact authorized manifest path**. Only previously verified immutable snapshots are reused. Subsequent navigation checks the manifest/event and source-file metadata stamps before using a cached index. A changed stamp triggers rebuild and full checks. The cache holds up to three indices (a **resource cache policy**, not a dataset limit); eviction and process shutdown clean temporary storage.
4. An explicit large export or project publication **recomputes the table SHA-256 checksums** before using the cached index. Complete linked-subtree exports can be sent using the new `GET /data/collection/<signed-token>/hierarchy/stream?node_id=...&revision=...` route, which streams a checksummed HDM-10 detached JSON artifact without assembling it into a huge browser-side JSON object. The signed manifest token, exact node identity and pinned manifest revision are required.
5. The existing XML Related Populations page uses indexed output-row counts for producer-verified linked collections. Legacy unlinked collections retain the existing inventory path. The shared viewer adds a **Download complete subtree (streamed)** control beside the existing detached and standard HDM download controls. Page status remains adjacent to the active hierarchy viewer.

## Compatibility and privacy

- Read-only page inspection, selection and streaming downloads do not change published CSV/TSV/XML files or scalar matrices.
- The existing JSON `extract`, standard HDM bundle, and explicit project save actions are kept for compatibility and **still materialize entire artifacts in memory**. The streamed linked JSON download does not automatically register a project artifact, nor does it replace the HDM-09 standard portable format.
- The temporary index is local and not persistent project data. Temporary storage capacity, full-table initial indexing cost, and source verification time remain real resource constraints. Caching is per process; multiple worker processes build independent indices.
- Metadata-stamp checks optimize read-only navigation following an initially SHA-verified build. These are not cryptographic checks on every request; strict checks are mandatory for complete exports/publication. The streamed artifact represents the validated indexed snapshot if the underlying source changes after export begins.
- Browser download progress is handled by the browser. There is no invented in-app byte-count percentage.
- Same-origin downloads only; the client constructs the stream URL from a server-provided, signed source-scoped route and never accepts arbitrary external URLs.

## Offline acceptance and unverified areas

Test `tests/test_hdm11_indexed_xml.py` verifies original inventory parity, disabled legacy eager-row loading on the hot path, exact streamed JSON checksums, revision invalidation after source modification, and two-workspace/thread isolation. `tests/test_hdm11_stream_browser.py` exercises the shared viewer's opt-in streaming callback locally with all external requests aborted. Existing HDM-10 browser and XML export regression suites remain in scope.

**Not verified in this test environment:** Flask server response streaming, hosted PAH workspace/module integration, cross-process cache reuse (not intended), extremely large on-disk benchmarks, and full streaming conversion to the HDM-09 portable type. Those are explicit later acceptance or enhancement items; no live-host success is implied.
