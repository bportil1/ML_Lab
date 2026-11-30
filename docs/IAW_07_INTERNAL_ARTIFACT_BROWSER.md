# IAW-07 — Internal Artifact Browser

Data → Internal Artifacts is a contextual Data option, preserving all five primary tabs and the three existing Data subsections. Refresh discovers current internal publications in the configured project only. The browser uses the existing interactive-table presentation. Details show producer authority, observation classification, recorded and verified lineage, recorded file hashes, verified members, and problems. Each selection pins both project-relative primary path and content identity. Identical content at distinct locations is not silently merged.

Explicit original XML structure inspection uses IAW-06 without loading aligned observations or running estimators. It shows hierarchy level counts, mapping candidates/exclusions, separate child tables and warnings. It does not claim statistical readiness. Missing or changed evidence is surfaced instead of repaired. No new database, imports, publication writes, or handoff. IAW-08 will implement verified handoff to Structural Uncertainty.

Validate: `PYTHONPATH=src python -m pytest -q tests/test_iaw*.py tests/test_ml_uw_16b_nested_data_navigation.py` with the existing UI dependencies installed. The browser route is available in the standalone and hosted public UI factory. Browser routes are GET-only and no-store; mount context determines project scope.
