# IAW-09 — Versioned HIA analysis artifacts and lineage

Builds on IAW-08. The seven existing HIA estimator POST routes remain read-only
unless the caller explicitly supplies `X-ML-Lab-Publish: explicit-analysis-publication`
with the normal validated analysis request. The Structural Uncertainty UI offers
an unchecked opt-in to publish each explicitly computed HIA result. JSON downloads
and manual file intake remain unchanged; manual sources cannot be published via
this workflow. This is run-and-save, not a client-supplied report upload or a
retroactive save of an already displayed result. No sandbox/SU generic exports
are promoted by this patch.

The server rechecks the IAW-08 source revision and complete source fingerprint
before committing. The versioned JSON contains the exact request configuration,
server-computed report, source artifact ID/path, original bridge binding digest,
structured source digest, source revision, estimator-specific binding digest (in
the report), ML Lab version and dependency versions. Results are marked result_only;
no topology is synthesized, no observations are generated, and no child joins occur.

Each publication is a single canonical JSON document under
`artifacts/hia_analysis/<sha256>.analysis.json`. The no-overwrite hard-link commit
from a private temporary file prevents readers seeing a partial document. Identical
bytes deduplicate, changed bytes create another identity. Invalid existing files
are never overwritten. A failed publication does not turn a valid estimate into
an analysis error. No new database, migration or background scan is introduced.
Discovery uses the dedicated producer directory and verifies the filename digest;
ordinary JSON and temporary files are ignored. The browser shows configuration,
source fingerprints, software versions and report; it never opens reports as HIA
observation inputs. The source publication's current identity/status is checked
separately from report integrity. The historical result remains readable if the
source changes, but the mismatch is visible. Descriptive lineage is intentionally
not marked authoritative: no historical replay, signature, or guarantee of
scientific validity is claimed. Software version labels alone are not an exact
source-code revision; full environment pinning and replay are later work.

Limitations: existing 16 MiB metadata parser bound applies; outputs requiring
more are rejected rather than silently truncated. Publication assumes a local
filesystem supporting hard links, and the existing project boundary policy; it
is not a hostile concurrent filesystem sandbox. Source verification is repeated
and may be expensive; optimization remains deferred. A hard crash may leave
ignored temporary files; lifecycle/recovery is IAW-11. Flask-dependent mounted
acceptance requires a Flask-enabled environment.

Next: IAW-10 producer generalization, IAW-11 lifecycle/recovery, IAW-12 integrated
acceptance. Backend/database optimization remains after the IAW sprint.
