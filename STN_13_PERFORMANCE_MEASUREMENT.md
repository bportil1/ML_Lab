# STN-13 — Local performance measurement

The benchmark runs each selected operation in a fresh local Python process.
It measures full source loading and the prerequisites for that operation.
It does not change the source or publish a checkpoint. Reports go to stdout
unless a new output file is explicitly requested. Existing files are never
overwritten.

## Run locally

From the ML_Lab repository with its environment activated

```bash
python -m ml_lab.data.structured_test_benchmark --rows 5000 --types 64 --depth 4 --fanout 2 --output stn13-synthetic.json
```

To measure an existing file, supply the exact column title and the relationship
rules that match its structure. This example assumes nested objects under
`children`. Use `--no-rules` for an unlinked network.

```bash
python -m ml_lab.data.structured_test_benchmark \
  --source /absolute/path/to/tests.csv --column test_instances \
  --rule '{"kind":"nested","field":"children"}' \
  --stages source index network graph --repeat 3 --timeout 180 \
  --output stn13-local.json
```

For a declared XML collection use `--collection-manifest` when the manifest
cannot be discovered beside the table. Header defaults to `present`; set
`--header auto` or `--header absent` as appropriate. The generated fixture
uses a spine with leaf siblings and deterministic IDs. It is not a model
of every real test collection.

## Reading the report

- `seconds` and `phase_seconds` cover computation after imports.
  `process_seconds` also includes process startup and imports.
- Peak RSS is a process high-water mark, including imports and retained
  prerequisites. Phase RSS values are cumulative high-water marks, not
  independent allocations. Baseline RSS helps interpret small measurements.
  RSS is reported in bytes on Linux and macOS, and null elsewhere.
- `--trace-python` additionally measures traced Python allocations after
  imports. Tracing adds overhead and does not capture all native allocations.
- Each stage starts from the source. The graph stage includes network
  construction and the first graph page. Statistics, patterns, motifs and
  attributes run their respective existing implementations. Attributes
  profiles the most frequent identified type.
- Repeated runs report medians and maximum peak RSS. A changed source revision,
  failed worker or timeout produces a nonzero exit status. Reports include
  source fingerprints and rule names. Review them before sharing.
- Normal mode requires the installed PAH_Shared matrix validator. The explicit
  `--owner-only` option skips that validator for development measurements.
  Results from that mode do not establish full integration performance.

## Reference measurement

A single owner-only Linux run used 5,000 synthetic rows, 64 test types,
depth 4, fanout 2 and 40,000 occurrences. These are observations from the
patch development environment. They are not performance guarantees.

| Operation | Computation seconds | Peak RSS MiB |
| --- | ---: | ---: |
| Source | 0.071 | 171.4 |
| Index | 0.625 | 179.5 |
| Network | 0.918 | 198.4 |
| Statistics | 1.382 | 199.1 |
| Patterns | 1.228 | 199.1 |
| Motifs | 1.321 | 198.4 |
| Attributes | 0.881 | 198.5 |
| Graph | 0.972 | 198.4 |

Baseline process peak was approximately 154 MiB before source loading.
The Shared validator was unavailable in this environment. Measure again on
the target machine with normal validation enabled. No memory ceiling or
automatic performance changes are introduced by this patch.
