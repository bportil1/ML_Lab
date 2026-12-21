# ML_Lab — User Manual

**A guided reference for scientific data preparation, structural uncertainty, and machine-learning experiments**

**PREPARED & AUTHORED BY**

**BRYAN PORTILLO**

*ML_Lab software development and documentation*

**Audience:** Researchers, software analysts, and users of the standalone or PAH-integrated ML_Lab application.

**Edition:** Source-aligned release guide for ML_Lab `0.32.0`.

---

## Start here

ML_Lab combines data exploration, model experiments, and structured-information analysis in one local research workbench. The Python API and CLI are useful for scripts; the optional web interface makes project-local workflows inspectable.

**First session:** Launch `ml-lab ui` → open **Data → Tabular Data** or **XML Data** → inspect source → explicitly select/activate a verified dataset → continue to **Feature Profiling**, **Representation**, **Comparison**, or **General ML Tools**. For structural sources, open **Structural Uncertainty** from its contextual link.

For complete installation requirements, see [INSTALL.md](INSTALL.md). No PAH host is necessary for standalone operation.

## 1. Understand the five-section workbench

| Main section | What it contains |
| --- | --- |
| **Data** | Tabular Data and XML Data; source inspection, transformation, guided extraction, dataset activation, Internal Artifacts, and contextual Structural Uncertainty. |
| **Feature Profiling** | Verified active-dataset summary, per-column distributions/roles, quality signals, and dependency inspection. |
| **Representation** | PCA/sklearn dimensionality-reduction previews, trainable autoencoder workflows, and structured transformations. |
| **Comparison** | Dataset, source-matched representation, experiment-run, and structural comparisons. |
| **General ML Tools** | Models, energy-based/RBM methods, optimization, generative and synthetic-data workflows, and explicit probabilistic graphs. |

Each section reflects an existing route. Not every operation executes immediately when you open its page: some views are read-only; others require you to explicitly save configuration or launch a run.

### Dataset context

The workbench maintains an active selected dataset with provenance, source verification, experiment identity/revision, and a generation marker. Selecting a source in Data does not silently replace the source of an existing training run. Use the explicit **Use consolidated dataset**, **Select dataset**, or **Use in workbench** actions to activate a source. Some destinations require numeric, finite, nonmissing values in selected columns.

An experiment's saved configuration and its completed run artifacts are separate objects. An old result is not automatically recomputed when you change an input.

## 2. Tabular Data: inspect before modeling

ML_Lab accepts CSV and TSV for tabular work. The inspector identifies likely structure such as columns, delimiter, encoding, header detection, and malformed rows. Profiling reports numerical and categorical summaries, duplicates, missingness, and supported descriptive relationships.

**In the UI:** Open Data → Tabular Data; choose a source file or directory; inspect its preview and profile; optionally select/activate the dataset for downstream work. Review warnings about malformed rows, missing values, and type inference rather than assuming they were repaired automatically.

CLI examples:

```bash
ml-lab data inspect /path/to/datasets --output analysis/data/inventory.json
ml-lab data profile /path/to/datasets --max-rows 0 \
  --output analysis/data/profile.json
ml-lab data compare /path/to/datasets \
  --output analysis/data/comparison.json
```

In this build, `--max-rows 0` profiles all valid rows. Pairwise relationship limits are separately configurable; `0` means no user-specified cap for the relevant current CLI option. Larger datasets and wide feature matrices may therefore use substantial time/memory. Prefer explicit budgets when necessary.

### Controlled transformations

Transformations are ordered recipes: preview first, inspect operations and diagnostics, then deliberately write a **derived** CSV/TSV. Available operation families include column selection/renaming, type coercion, missing-value treatment, duplicate removal, filters, joins/pivots, encoding, scaling, and opt-in outlier handling.

```bash
ml-lab data transform /path/to/source.csv --recipe /path/to/recipe.json --preview
ml-lab data transform /path/to/source.csv --recipe /path/to/recipe.json \
  --output /path/to/derived/source-clean.csv
```

Outputs include transformation provenance and hashes. The original source is not the default output target. Overwriting an existing *derived* destination is a separate explicit operation. Use `ml-lab data lineage /path/to/derived/source-clean.csv` to inspect supported transformation provenance.

> **Data integrity:** A change in column types, filtering policy, or missing-value treatment can change the interpretation of subsequent model results. Preserve and review recipes alongside their outputs.

## 3. XML Data: single sources and collections

XML is hierarchical by construction. ML_Lab exposes structure inspection, guided record-root/field selection, preview, and dataset materialization without treating every XML file as already tabular.

### Single XML file

1. Open **Data → XML Data** and select a local XML source.
2. Inspect the source's namespace-aware paths, attributes, repeated/optional branches, and candidate record roots.
3. Choose the record root, fields, and supported one-to-many rules explicitly.
4. Preview the tabular result and inspect missing/null provenance and output diagnostics.
5. Materialize the derived CSV/TSV when the extraction matches your intended observation unit.
6. Explicitly activate the resulting dataset to continue into profiling and modeling.

### XML collection

1. Choose **XML collection**, supply a source directory, and optionally apply include/exclude patterns or a user-selected inventory budget.
2. Review discovered files, structural similarities, and suggested groupings. Similarity is advisory—not proof that sources represent equivalent records.
3. Select a structural group and a shared extraction recipe.
4. Preview consolidated records and evaluate missing paths, optional fields, one-to-many handling, and separate child tables.
5. Export the consolidated dataset and associated manifest/lineage records; activate the verified derived table if appropriate.

Headless inventory and comparison:

```bash
ml-lab data xml-collection-inventory /path/to/xml_collection \
  --output analysis/data/xml_collection_inventory.json
ml-lab data xml-collection-compare /path/to/xml_collection \
  --output analysis/data/xml_collection_similarity.json
```

**Null and hierarchy distinction:** An absent XML path, explicit `xsi:nil`, and a missing attribute are different forms of missingness. A flattened table is not automatically the original XML hierarchy. When analysis requires the source tree, use verified original XML structure/mapping artifacts rather than reconstructing ancestry from display columns.

## 4. Internal Artifact Browser

Open **Data → Internal Artifacts** to discover existing project-local ML_Lab publications. The browser inspects recognized artifact identities, producer schemas, members, integrity checks, and lineage. Refreshing it does not run a scientific analysis.

For a verified XML collection publication, you can inspect original XML structure, activate its consolidated table, or request an eligible Structural Uncertainty handoff. Saved analysis reports are **results**, not automatically observation datasets.

Integrity verification answers whether recorded files match; it does not establish that every statistical assumption or experimental conclusion is valid.

## 5. Feature Profiling

Once a verified tabular dataset is active, open **Feature Profiling** to inspect individual features and selected pairs. Depending on the data, the interface provides distributions, inferred roles, missingness, cardinality, numeric statistics, and an interactive relationship matrix.

Select an off-diagonal matrix cell to open pair details and the reported paired-observation count. Relationship methods can include Pearson/Spearman and discretized mutual information where eligible. The full report and the display's column/page limits are distinct.

> **Interpretation:** Correlation and mutual information describe association under the method and data used. They do not establish causality. A column with no eligible estimate must not be interpreted as zero dependence.

## 6. Structural Uncertainty and hierarchical information

Structural Uncertainty works with typed structural objects and verified source bindings. Supported analysis surfaces include structural summaries, node/neighbor statistics, branch and level information, conditional relationships, whole-network accounting, hierarchical comparisons, and explicit probabilistic graph workflows where their prerequisites are met.

### Input routes and provenance

- **XML and XML collection:** Retain original structure when verified original-hierarchy and lineage artifacts are available.
- **CSV/TSV:** Treat header names as exact variables and rows as aligned records. A header such as `/level1/level2/quantity` can automatically produce a *header-encoded hierarchy*. Other separators require explicit selection; non-absolute or ambiguous headers may remain flat.
- **Graph and structured objects:** Use supported schema/adapter routes with validated topology, observations, and capabilities.

The path structure encoded by column names does not prove original XML occurrence structure, record independence, causal edges, or statistical dependence. Empty CSV cells are not automatically interpreted as missing observations, and numeric-looking strings are not silently converted in the structural adapter.

### Analysis workflow

1. Select and verify a supported source from Internal Artifacts or the Structural Uncertainty source selector.
2. Inspect the declared graph/tree topology, node identities, observation alignment, and available analysis capabilities.
3. Choose a node, branch, level, or eligible network scope; inspect structural eligibility warnings before calculating statistics.
4. Run the requested analysis and distinguish observed association from a conditional-independence model assumed by a method.
5. Review result lineage, estimator configuration, source fingerprint, and exported artifacts where provided.

The graphical workspace supports inspection of hierarchies and relationships. Some views require compatible PAH_Shared graph/matrix resources. A missing aligned-observation record can block network-information analysis even if a tree diagram renders successfully.

### Explicit probabilistic models

The General ML Tools contextual workflow allows declared finite-categorical probabilistic models to be fitted or queried. These are distinct from empirical MI graphs; an observed relationship does not automatically become a conditional probability distribution.

## 7. Representation

The Representation section lets you fit dimensionality-reduction methods to a selected verified numeric dataset. Available methods include PCA and registered sklearn methods such as SVD, ICA, Kernel PCA, Isomap, t-SNE, and NMF, subject to their actual estimator capabilities.

- **Preview:** Fit a method, inspect latent coordinate summary and plots, and—only where supported—reconstruction diagnostics. The preview itself does not save a trained model or create an experiment run.
- **Trainable autoencoders:** Configure existing MLP/Transformer autoencoder experiments, explicitly run training, and review verified outputs.
- **Comparison:** Compare source-matched representations and supported geometry/reconstruction measures.

**Method limitations:** t-SNE is fit-only here and cannot transform new samples or reconstruct inputs. Isomap has no supported inverse in this UI. Do not use a reconstruction control for a method lacking that capability. Training-set reconstruction is not a held-out performance claim.

## 8. Comparison

The Comparison section supports multiple different questions:

| Comparison | Meaning |
| --- | --- |
| Dataset comparison | Structural overlap, possible duplicates/relationships, and source-level diagnostics. |
| Representation comparison | Matched-source embeddings and available numerical/geometry/reconstruction diagnostics. |
| Experiment comparison | Saved model runs, metrics, and verified artifacts within their recorded context. |
| Structural comparison | Hierarchy and network comparisons where the input contracts permit them. |

Comparison views are not a license to mix incompatible observation units or to treat preprocessing differences as controlled experiments. Confirm that compared results share the appropriate source and evaluation conditions.

## 9. General ML Tools and recorded experiments

### Models

Choose an active dataset, create or open an experiment, configure a supported family/method, and save an explicit model revision before launching work. Available families include classification, regression, clustering, representation, RBM, and GAN. The editor preserves experiment revisions and run ownership; opening an old configuration does not launch it again.

**Typical supervised model flow:** select predictors/target → configure estimator and validation → save configuration → run → inspect metrics, candidate selection, artifacts, and holdout evaluation where provided.

### Energy-based models

Registered RBM families include Bernoulli, Gaussian, and Student-t Product-of-Experts models. Stable training uses supported contrastive divergence (CD-k) configurations and output diagnostics. Use the model UI or CLI; training requires the energy/PyTorch extra.

```bash
ml-lab list-rbms
ml-lab list-energy-training
ml-lab rbm-train /path/to/numeric-data.csv --family bernoulli \
  --hidden-dim 8 --epochs 100 --output /path/to/results/rbm
```

### Optimization

The recorded experiment workflow supports Firefly and Random Search for eligible numeric configuration controls. An optimization run is associated with an existing saved model revision; it does not automatically replace the saved configuration with its best candidate.

```bash
ml-lab list-optimizers
```

### Generative and synthetic data

You can configure statistical synthetic-data generators and compatible GAN/RBM-backed generation. Generated data is a derived research artifact, not a substitute for the original observations. GAN/RBM synthetic generation in the experiment workflow may retrain the configured model for that run rather than reuse weights from another run.

## 10. Headless CLI reference

The CLI does not expose every browser workflow. Use `ml-lab <command> --help` for supported options on the installed release.

| Command | Purpose |
| --- | --- |
| `ml-lab list-estimators` | Inspect registered classification, regression, and clustering estimators. |
| `ml-lab data inspect PATH` | CSV/TSV/XML source inventory. |
| `ml-lab data profile PATH` | Tabular distributions, quality, and relationships. |
| `ml-lab data compare PATH` | Compare tabular datasets. |
| `ml-lab data transform SOURCE --recipe FILE` | Preview or materialize a derived table. |
| `ml-lab data lineage PATH` | Trace supported tabular transformation provenance. |
| `ml-lab data xml-collection-inventory DIR` | XML source discovery and metadata. |
| `ml-lab data xml-collection-compare DIR` | XML structural similarity/advisory grouping. |
| `ml-lab classify DATA --label LABEL` | Classification candidate selection and reporting. |
| `ml-lab regress DATA --target TARGET` | Regression candidate selection and reporting. |
| `ml-lab cluster DATA` | Clustering candidate evaluation and stability options. |
| `ml-lab represent DATA --method pca` | Numeric representation and optional reconstruction. |
| `ml-lab rbm-train DATA` | Stable RBM training, with optional energy backend. |
| `ml-lab gan DATA` | Numeric GAN training, with optional neural backend. |
| `ml-lab experimental list` | List opt-in experimental modules without loading them. |
| `ml-lab ui` | Start the standalone local graphical workbench. |

Example:

```bash
ml-lab classify /path/to/data.csv --label outcome --algorithms rf lda \
  --output /path/to/results/classification
ml-lab cluster /path/to/data.csv --algorithms kmeans birch \
  --output /path/to/results/clustering
```

Output directories vary by command and chosen path; machine-learning artifacts can include JSON reports, metrics CSVs, fitted models, checkpoints, and experiment records.

## 11. Standalone and PAH-hosted behavior

ML_Lab's engine and dataset state remain ML_Lab's responsibility. PAH can discover the published adapter, launch module UI processes, bind the selected workspace to them, and surface supported artifacts and job observations.

A newly launched PAH module instance receives host-assigned process identity, port, and runtime directory. Its browser state and default profile/derived outputs are instance-scoped. Deliberately opening the **same writable project** in two instances can still cause conflicts for shared experiment or explicit output files; process isolation is not a database transaction across separate processes.

Do not move ML_Lab source into PAH's installed `modules/` directory to achieve integration. Install the standalone ML_Lab package into the environment used by PAH, and rely on its published integration entry points. Installation steps and dependency constraints are in [INSTALL.md](INSTALL.md).

## 12. Troubleshooting and good analytical practice

| Symptom | Action |
| --- | --- |
| No active dataset | Select and activate a compatible CSV/TSV or verified derived XML table. |
| Feature profile differs from a previous run | Check source SHA-256, transformation recipe, and selected columns/revision. |
| XML fields appear absent | Inspect source-path absence versus explicit nil/missing attributes and the selected extraction rule. |
| Structural analysis says observations are unaligned | Verify the source's declared observation unit and supported aligned-record contract. |
| Graph renders but statistics are unavailable | Structural topology and statistical observations have separate prerequisites. |
| Representation reconstruction disabled | The selected method may not have a supported inverse. |
| Model training unavailable | Check saved configuration, data validation, required optional backend, and run status. |
| PAH shows another module instance | Confirm the instance ID and project binding; avoid relying on the currently selected host workspace alone. |
| Published artifact verification fails | Check file membership, hashes, producer version, and source-lineage references before reuse. |

Keep raw inputs, explicit recipes, experiment revisions, and original observations alongside derived reports. Treat exploratory dependence and model-comparison results as descriptions under documented conditions, not causal or universally general conclusions.

## Glossary and attribution

| Term | Meaning |
| --- | --- |
| **Active dataset** | Explicitly selected, verified table used as context for scientific workbench operations. |
| **Derived dataset** | New materialized dataset generated by an explicit transformation or extraction. |
| **Provenance** | Recorded source, transform, configuration, and output identity information. |
| **Structural object** | Validated graph/tree/table representation with explicit topology and optional observations. |
| **Header-encoded hierarchy** | Hierarchical layout inferred from declared path-like column headers, not reconstructed XML ancestry. |
| **MI / conditional information** | Statistical dependency measurements requiring eligible observations and explicit interpretation. |
| **Experiment revision** | Saved configuration state associated with tracked model runs and outputs. |
| **PAH** | Optional orchestrator for launching and coordinating independent applications, including ML_Lab. |

**Document author: Bryan Portillo. ML_Lab software development and research integration: Bryan Portillo.** This guide distinguishes established ML methods and adapted ideas from earlier research implementations from the ML_Lab application interfaces and workflows described here. Scientific results and their reproducibility remain dependent on documented inputs, assumptions, and execution environment.

### Importing portable Code Analyzer analysis exports

Code Analyzer GS-22 produces a `code-analyzer.structured-export@1` ZIP. Import
an explicitly selected local file into a new directory inside your ML_Lab
project (create the parent directory first):

```bash
ml-lab data import-analysis /path/to/code-analysis-export.zip --output /path/to/project/analysis/code_analysis_import
```

The importer verifies member checksums, record counts, snapshot/revision seals,
graph endpoints and derived tables against the retained snapshot. No Code
Analyzer installation, parser execution, producer database access, network
access or arbitrary ZIP member extraction is required. Integrity checks do not
establish producer authenticity or current source freshness.

Open `file_metrics.csv` or `graph_metrics.csv` in Data Lab. Keep `source_id`,
`language`, `file_status`, and (for graph metrics) `lens` as metadata unless
explicitly choosing an appropriate encoding. Blank numeric cells indicate
unavailable metrics, not zero. These descriptive units do not establish
independent observations or a prediction target.

In Structured Uncertainty, open a generated `*.structured.json` as a validated
StructuredObject. The AST is a validated tree/forest; control flow, source
sequence, file overview and candidate relationship graphs are separate lenses.
No graph node is inferred to be an observation. Original graph records and
evidence mappings are attached to each node/edge. The original retained ZIP
preserves all native parser artifacts and source text. This is a CLI import,
not a direct ZIP upload workflow in the UI.

By default all available nonempty graph lenses are converted. Repeat `--lens`
(e.g. `--lens ast_graph_view --lens system`) to select a subset. Empty and
unselected lenses are reported in `import_receipt.json`; no synthetic nodes
are added. Historical or partial archives require `--allow-historical`.
The output includes the exact private original ZIP and a receipt linking every
output to its archive and analysis revision. The output directory must not
exist. Store outputs outside tracked source folders: the ZIP contains source text.

```python
from ml_lab.structured.adapters import AnalysisExport, cross_module_adapters

package = AnalysisExport.load("code-analysis-export.zip")
frame = package.metric_frame()  # nullable integer metrics; metadata kept as strings
ast = cross_module_adapters().adapt("analysis_export:ast_graph_view", package).object
for relationship in package.records("relationships.jsonl"):
    pass  # inspect all retained targets and candidate statuses
```

Candidate or syntactic relationships are not verified semantic, causal,
probabilistic or runtime execution links. The package and projections are
loaded in memory, subject to available memory and intrinsic format limits.


## Hierarchical DataMatrix: nested JSON and XML relationships (HDM-12)

Use **Inspect structured cell** from the **Working matrix** to open a JSON-valued cell as a read-only hierarchy, select and preview subtrees, extract them, create child DataMatrices, and explicitly project ordered rows and fields. Use **Save selected projection** or the related explicit Save controls to publish a reusable typed bundle; **Load saved hierarchies** reopens it from the current project. For producer-verified XML collections, use **Related XML populations → Hierarchical DataMatrix** to navigate occurrence relationships; **Download complete subtree (streamed)** emits linked JSON, while **Download standard HDM bundle** emits the separate portable format.

Neither extracted records nor saved hierarchical bundles are automatically activated as scalar scientific datasets. For full instructions, precise distinction between source links and header hierarchies, schema/format policy, validation, and open deployment acceptance checks, see [HDM_12_ACCEPTANCE.md](HDM_12_ACCEPTANCE.md).
