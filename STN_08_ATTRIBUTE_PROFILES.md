# STN-08 — Attribute profiles by type and context

Build the dataset network and select **Attribute profiles**. Choose a test
type to view its attributes. Use **Incoming contexts** to restrict the profile
to occurrences with a selected incoming relationship role. Scalar value
frequencies and source occurrences are available from the profile browser.

## Definitions

* Attributes are direct properties of each identified test object, excluding
  @ID. Nested objects and arrays are counted by shape. Their contents are
  available through source inspection and are not flattened into attributes.
* Missing means the property is absent. Explicit null is present and counted
  separately. Distinct scalar counts exclude null and containers. Numeric
  ranges use exact decimal values, returned as text.
* Scalar frequencies distinguish strings, numbers, booleans and null.
  Numerically equal decimal values share an identity. Objects and arrays
  have no scalar frequency entries.
* An incoming context consists of the selected relationship kind, field and
  source test type. An occurrence without a selected incoming edge has the
  entry context. Multiple incoming roles can overlap, so context counts may
  exceed the total number of occurrences. Row counts count distinct source rows.

## Processing

The endpoint revalidates the source revision and selected relationship rules.
Profiles currently rebuild on each request and retain distinct scalar identities
in memory. Large-input memory and latency measurement remains STN-13 work.

## Local verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stn0*.py' -v
node --check src/ml_lab/ui/static/ml_lab_matrix_working.js
```

Tests use the CSV owner reader with the Shared snapshot validator substituted.
Live browser acceptance requires the installed ML_Lab/PAH_Shared UI.
