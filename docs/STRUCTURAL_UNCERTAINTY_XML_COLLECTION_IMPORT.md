# Structural Uncertainty — verified XML collection intake

## Why the original manifest failed

An XML-C5 or XML-C7 collection exporter writes a data table
(`analysis/data/xml_collection.csv`) **and** a descriptive collection manifest
(`analysis/data/xml_collection.csv.collection.json`). The manifest schema is
`ml-lab.xml-collection-materialization@1`; it is not a StructuredObject
population. Interpreting it as arbitrary nested JSON produces no aligned rows.
The whole-network information estimator correctly refuses such an input.

## Added import workflow

1. In **ML_Lab → Structural Uncertainty**, use the local-file selector.
2. Select `analysis/data/xml_collection.csv.collection.json` and leave format
   on **Auto**, or choose **XML collection manifest — verified table**.
3. The importer opens **only the sibling CSV/TSV** under the same project.
   The manifest's recorded absolute path is not followed, which also supports
   moving a complete export (table and manifest together) between project folders.
4. It verifies the table's SHA-256 hash, header, row count, and XML null/empty
   encoding contract before exposing aligned records to the estimators.
5. The original `__source_file` and `__source_row` are retained in each
   observation's `source_ref` rather than treated as measured XML variables.
   The `Comments` column is decoded into per-cell `source_reason` metadata, not
   treated as a statistical variable. Distinct states include **empty value**,
   **absent path**, **missing attribute**, and **explicit xsi:nil**.
6. Source files, published tables, manifests and scientific results remain
   unchanged; import and analysis are read-only and opt-in.

## Scientific interpretation

The observation population is the **extracted CSV/TSV record rows**, not the
number of XML files, structural graph nodes or XML elements. A collection of
four XMLs may contain four records, fewer records or many records, depending on
the selected record root. Multiple records within one XML source are not
necessarily independent samples. Their provenance remains available for
blocking/grouping and methodological decisions.

The workbench defaults to **five paired rows** for whole-network estimates.
If there are only four total observations, estimates at that default will be
labeled insufficient-support. The minimum can be *explicitly* set as low as
two for exploratory calculations, but no inferential validity is implied.

The companion CSV is a *flattened extraction*. The initial structural view
therefore shows the verified table's column layout, **not** a fabricated
reconstruction of nested XML ancestry. Genuine XML path levels would require a
separate, explicit canonical-path-to-exported-column mapping contract from the
collection exporter. The manifest currently does not reliably provide that
mapping for all repeated-field strategies and namespace collisions.

Ordinary CSV/TSV imports retain their existing behavior. To preserve the XML
collection's lossless `\\N` / `\\E` encoding, select the **collection manifest**
rather than the raw companion table. Only the manifest's main dataset is opened. Optional child tables are not silently
joined to main rows, and joined repeated values remain single exported
strings rather than fabricated extra observations. The export is never sampled
silently.

## Local acceptance

```bash
cd ~/cluster/ML_Lab
PYTHONPATH=src python -m pytest -q tests/test_xml_collection_structural_analysis_bridge.py tests/test_structured_single_file_intake.py tests/test_structured_whole_network.py
```
