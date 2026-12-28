# ML_Lab

**A local-first machine-learning and structural-data research workbench**

**PREPARED & AUTHORED BY**

**BRYAN PORTILLO**

*ML_Lab software development and documentation*

ML_Lab combines a reusable Python machine-learning engine, a command-line interface, and an optional local web workbench. It supports inspection and preparation of tabular and XML data, scientific feature analysis, representations, comparisons, configured learning experiments, and reusable analysis artifacts. It works independently or as an optional module of **Project Assistant Host (PAH)**.

> **Scope.** ML_Lab owns its datasets, experiment specifications, computations, and results. PAH can launch and supervise instances and provide workspace context and supported artifact handoffs; PAH is not required to operate ML_Lab.

## Capabilities at a glance

| Area | What you can do |
| --- | --- |
| **Data** | Inspect CSV/TSV and XML sources; profile, preview, transform, compare, and materialize derived datasets without overwriting originals by default. |
| **XML collections** | Inventory and compare XML structures; review groups, configure shared extraction recipes, preview combined records, and export CSV/TSV with associated metadata. |
| **Feature Profiling** | Inspect active-dataset columns, distributions, data quality, missingness, and pairwise relationships with explicit measurement limits and provenance. |
| **Structural Uncertainty** | Examine verified structural objects and hierarchies, node and level statistics, empirical associations, conditional information, and explicitly declared probabilistic models where eligible. |
| **Representation** | Preview PCA and supported sklearn transformations; configure trainable MLP and Transformer autoencoders and inspect verified results. |
| **Comparison** | Compare datasets, representations, and recorded experiment runs without silently changing the active source or reference model. |
| **General ML Tools** | Configure classification, regression, clustering, energy-based/RBM, generative/GAN, synthetic-data, and supported optimization workflows. |
| **Experiment records** | Maintain project-local experiment revisions, run histories, output registration, verification, and result comparisons. |

The graphical workbench has five main areas: **Data → Feature Profiling → Representation → Comparison → General ML Tools**. Under Data, **Tabular Data** and **XML Data** are separate input workflows; **Internal Artifacts** and **Structural Uncertainty** are available as contextual tools.

## Quick start

Requirements: **Python 3.10+**, a compatible local Python environment, and the source/data you are authorized to analyze.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ml-lab --help
ml-lab list-estimators
```

The optional web UI is available with the `ui` extra and its compatible **PAH_Shared 0.4.x** dependency. Install that dependency from an authorized source or local wheel if it is not available to your package installer, then run:

```bash
python -m pip install -e '.[ui]'
ml-lab ui --host 127.0.0.1 --port 5055
```

Open `http://127.0.0.1:5055` locally. The browser interface binds to loopback by default. **PAH is not required for the standalone UI.** For complete prerequisites, troubleshooting, and PAH integration, read [INSTALL.md](INSTALL.md).

### Inspect a dataset

```bash
ml-lab data inspect /path/to/datasets --output analysis/data/inventory.json
ml-lab data profile /path/to/datasets --output analysis/data/profile.json
ml-lab data xml-collection-inventory /path/to/xml_collection \
  --output analysis/data/xml_collection_inventory.json
```

These operations inspect sources; they do not overwrite them. Numeric modeling and some advanced analysis functions require additional optional dependencies.

## How the research workbench fits together

1. **Data:** inspect or extract inputs and explicitly activate a derived or existing dataset.
2. **Feature Profiling:** confirm the selected columns, their quality, and measured associations.
3. **Representation:** preview embeddings or configure reusable trainable representations.
4. **Comparison:** review results or source-matched experiments.
5. **General ML Tools:** configure, train, and evaluate supported models under project-local experiment records.

**Structural Uncertainty** is available as an additional workflow for structured data and hierarchies. For example, a CSV column named `/level1/level2/quantity` may encode a *header-derived* hierarchy. This does **not** reconstruct original XML occurrences or establish statistical dependencies.

## Hierarchical DataMatrix (HDM-00–12)

In the **Working matrix**, choose **Inspect structured cell** to navigate JSON-valued cells without modifying source text. Select subtrees, extract them, create ordered child/projection DataMatrices, and explicitly **Save** or **Load saved hierarchies** in the active project. Verified XML collections additionally offer producer-linked hierarchy navigation and an opt-in streamed complete linked subtree download. Saved hierarchical matrices are **not automatically registered scientific datasets**. See [HDM_12_ACCEPTANCE.md](HDM_12_ACCEPTANCE.md) for exact user steps, accepted formats, local validation commands, and remaining live-host checks.

## Standalone versus PAH-integrated

| Capability | Standalone ML_Lab | ML_Lab launched through PAH |
| --- | --- | --- |
| Scientific operations and project data | ML_Lab-owned | Still ML_Lab-owned |
| CLI, Python API and local UI | Available with relevant dependencies | Module UI and integration interfaces when installed |
| Project and experiment records | ML_Lab-managed | ML_Lab-managed |
| Application launch and process supervision | Start locally | PAH can supervise independently launched instances through its runtime adapter |
| Workspace association and artifact handoffs | Managed locally | Additional host context and supported artifact discovery/handoff |
| Central instance/job visibility | Module-specific | Available where PAH and module telemetry contracts support it |

An independent process does not make concurrently writing **the same project files** automatically conflict-free. Use separate output roots or coordinate shared-project writes.

## External communication boundary

ML_Lab's implemented dataset readers, estimators, model training and checkpoint
loading use local inputs and installed libraries. This release has no managed
remote dataset/model downloader or external ML service. Direct CSV model loaders
normalize inputs to absolute filesystem paths before invoking pandas, preventing
its implicit URL transport selection while retaining local compression inference.
Installing packages or
acquiring sources through PAH remains governed by the host's external
communication policy; standalone package installation is outside ML_Lab's runtime.

The Workbench serves scripts, styles, graph/matrix assets and API requests from
its own origin. A document-scoped Content Security Policy restricts automatic
cross-origin resource loading and form submissions, even when PAH permits
external services. Same-origin API calls, local rendering and blob/data image
exports remain supported. The policy also covers SVG document responses. It
preserves any stronger enclosing-host CSP and does not prohibit PAH iframe
embedding. It does not alter scientific computations or add a second permission
store. Future managed external executors must check the PAH_Shared runtime policy
contract before each external operation.

This is application-level protection, not a network sandbox: a remote deployment's
own origin, OS-mounted network filesystems, untrusted executable model checkpoints,
third-party library behavior and user-written Python are not isolated by this
policy. Use trusted checkpoints and authorized local inputs. Existing open
browser documents must be reloaded to receive the new response headers.

## Guides

- [USER_MANUAL.md](USER_MANUAL.md) — workflows, scientific interpretation, experiment management, and troubleshooting.
- [INSTALL.md](INSTALL.md) — independent installation, optional dependencies, fresh setup, PAH integration, and verification.

## Research interpretation and attribution

ML_Lab includes established machine-learning methods alongside implementation and integration work documented here. It incorporates or adapts ideas from earlier Classifier Generator, HSQA_DBN, and other research software; these antecedents are not presented as newly invented algorithms. Named third-party libraries and methods retain their own identities.

**ML_Lab development and documentation: Bryan Portillo.** Capability descriptions refer to this repository's implemented interfaces; advanced workflows depend on installed optional components and valid input artifacts.

### Hierarchical DataMatrix intake (HDM-02)

Structured JSON-like values in CSV/TSV cells remain **unchanged scalar source text** until explicitly inspected. The optional read-only owner-bound API `ml_lab.data.inspect_owned_structured_cell` (or `inspect_selected_structured_cell` for a verified project selection) returns strict JSON diagnostics, source revision binding, and a `pah-shared.hierarchical-datamatrix@1` reference. It requires PAH_Shared HDM-01. See [HDM_02_INTAKE.md](HDM_02_INTAKE.md) for usage, policy and limitations; recursive UI navigation and extraction are subsequent sprints.

### Local test comment links

Open **Tools → Test comment links**. Verify a Code Analyzer structured ZIP,
download its verified copy, or export retained comments as JSON. Historical or
partial ZIPs require explicit permission. The ZIP contains private source text.
Verification checks archive and snapshot consistency; it does not authenticate
the producer or recheck live source files.

To link comments, select the comments file and a test CSV or explicitly choose
the verified active CSV. Enter the JSON-list column name. Optionally enter the
nested child-list field (for example, `children`) to count parent–child edges.
A reference such as `T0510` is a candidate match to an `@ID` or `ID` value.
Numeric IDs are padded to four digits and prefixed with T. Explicit phrases such
as `T0300 test group 1` assign candidate groups on the same line. Multiple
assignments remain ambiguous. Group edges count selected child-field
relationships across those assignments. Source-list order alone is never
treated as execution order. Download the full report for occurrences, evidence,
counts, group co-occurrences and graph views.

The standalone standard-library script is also available as
`src/ml_lab/test_comment_links.py` or as `atlas_test_comment_links.py`.

```bash
python src/ml_lab/test_comment_links.py export-comments analysis.zip --output comments.json
python src/ml_lab/test_comment_links.py link comments.json tests.csv --column test_instances --children-field children --output links.json
```

Add `--allow-historical` to the export-comments command only when intentionally
using historical or partial evidence. Output files must not already exist.
