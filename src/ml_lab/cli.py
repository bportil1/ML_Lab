from __future__ import annotations

import argparse
import json

from ml_lab import classification, clustering, data, energy_based, generative, optimization, regression, representation
from ml_lab.classification.reporting import save_results as save_classification_results
from ml_lab.clustering.reporting import save_results as save_clustering_results
from ml_lab.regression.reporting import save_results as save_regression_results
from ml_lab.generative.gan.reporting import save_result as save_gan_result
from ml_lab.energy_based.training.reporting import save_result as save_rbm_training_result
from ml_lab.representation.reporting import save_result as save_representation_result
from ml_lab.registry import list_estimators
from ml_lab.core.serialization import to_jsonable


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-lab",
        description="Reusable machine-learning operations engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list-estimators", help="List registered estimators")
    listing.add_argument("--task", choices=["all", "classification", "clustering", "regression"], default="all")

    sub.add_parser("list-rbms", help="List stable restricted Boltzmann machine families")
    sub.add_parser("list-energy-training", help="List stable energy-based training schemes")
    sub.add_parser("list-optimizers", help="List registered generic optimization algorithms")

    data_parser = sub.add_parser("data", help="Inspect and prepare unknown datasets")
    data_sub = data_parser.add_subparsers(dest="data_command", required=True)
    data_inspect = data_sub.add_parser("inspect", help="Inventory CSV/TSV/XML files without modifying them")
    data_inspect.add_argument("paths", nargs="+", help="File(s) or directories to inspect")
    data_inspect.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    data_inspect.add_argument("--include-hidden", action="store_true", help="Include hidden files/directories")
    data_inspect.add_argument("--preview-rows", type=int, default=20, help="Rows sampled for structural detection")
    data_inspect.add_argument("--output", default="analysis/data/inventory.json", help="Inventory JSON destination")

    analysis_import = data_sub.add_parser("import-analysis", help="Verify and import a local structured analytical ZIP")
    analysis_import.add_argument("archive", help="Explicit local Code Analyzer structured export ZIP")
    analysis_import.add_argument("--output", required=True, help="New local output directory (must not exist)")
    analysis_import.add_argument("--lens", action="append", choices=["system", "ast_graph_view", "source_sequence_view", "graph_view", "control_flow_view"], help="Repeat to select graph projections; defaults to all available lenses")
    analysis_import.add_argument("--allow-historical", action="store_true", help="Explicitly accept a historical or partial export")

    xml_inventory = data_sub.add_parser("xml-collection-inventory", help="Safely inventory a directory of XML sources")
    xml_inventory.add_argument("directory", help="Local directory containing XML sources")
    xml_inventory.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    xml_inventory.add_argument("--include-hidden", action="store_true")
    xml_inventory.add_argument("--include-glob", action="append", default=None, help="Repeatable XML filename/relative path glob")
    xml_inventory.add_argument("--exclude-glob", action="append", default=[], help="Repeatable exclusion glob")
    xml_inventory.add_argument("--max-files", type=int, default=None)
    xml_inventory.add_argument("--max-entries", type=int, default=None)
    xml_inventory.add_argument("--max-total-bytes", type=int, default=None)
    xml_inventory.add_argument("--max-file-bytes", type=int, default=None)
    xml_inventory.add_argument("--output", default="analysis/data/xml_collection_inventory.json")

    xml_compare = data_sub.add_parser("xml-collection-compare", help="Compare XML collection structures without merging datasets")
    xml_compare.add_argument("directory", help="Local directory containing XML sources")
    xml_compare.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    xml_compare.add_argument("--include-hidden", action="store_true")
    xml_compare.add_argument("--include-glob", action="append", default=None)
    xml_compare.add_argument("--exclude-glob", action="append", default=[])
    xml_compare.add_argument("--max-files", type=int, default=None, help="Discovery inventory maximum; XML-C2 has no separate parsed-source cap")
    xml_compare.add_argument("--max-entries", type=int, default=None)
    xml_compare.add_argument("--max-total-bytes", type=int, default=None)
    xml_compare.add_argument("--max-file-bytes", type=int, default=None)
    xml_compare.add_argument("--max-unique-paths", type=int, default=None)
    xml_compare.add_argument("--minimum-similarity", type=float, default=0.80)
    xml_compare.add_argument("--output", default="analysis/data/xml_collection_similarity.json")

    data_profile = data_sub.add_parser("profile", help="Profile CSV/TSV structure, quality, distributions, and relationships")
    data_profile.add_argument("paths", nargs="+", help="File(s) or directories to profile")
    data_profile.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    data_profile.add_argument("--include-hidden", action="store_true", help="Include hidden files/directories")
    data_profile.add_argument("--preview-rows", type=int, default=20, help="Rows sampled for structural detection")
    data_profile.add_argument("--max-rows", type=int, default=0, help="Maximum rows profiled per file; 0 profiles all valid rows")
    data_profile.add_argument("--relationship-rows", type=int, default=0, help="Maximum profiled rows used for pairwise relationship metrics; 0 uses all profiled rows")
    data_profile.add_argument("--max-relationship-columns", type=int, default=0, help="Maximum eligible columns included in pairwise relationship analysis; 0 uses all")
    data_profile.add_argument("--max-relationship-pairs", type=int, default=0, help="Maximum relationship records retained; 0 keeps all computed pairs")
    data_profile.add_argument("--outlier-iqr-multiplier", type=float, default=1.5, help="IQR fence multiplier for univariate outlier flags")
    data_profile.add_argument("--random-state", type=int, default=42)
    data_profile.add_argument("--output", default="analysis/data/profile.json", help="Profile JSON destination")

    data_compare = data_sub.add_parser("compare", help="Compare discovered CSV/TSV datasets and infer likely relationships")
    data_compare.add_argument("paths", nargs="+", help="File(s) or directories to compare")
    data_compare.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    data_compare.add_argument("--include-hidden", action="store_true", help="Include hidden files/directories")
    data_compare.add_argument("--max-pairs", type=int, default=0, help="Maximum pairwise comparisons; 0 compares every pair")
    data_compare.add_argument("--output", default="analysis/data/comparison.json", help="Comparison JSON destination")

    data_transform = data_sub.add_parser("transform", help="Preview or apply an explicit non-destructive transformation recipe")
    data_transform.add_argument("source", help="CSV/TSV source file")
    data_transform.add_argument("--recipe", required=True, help="Transformation recipe JSON file")
    data_transform.add_argument("--preview", action="store_true", help="Preview the transformation without writing a derived dataset")
    data_transform.add_argument("--preview-rows", type=int, default=50, help="Rows included in preview output")
    data_transform.add_argument("--output", default=None, help="Derived CSV/TSV path; defaults under analysis/data/derived")
    data_transform.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing derived output; raw sources are never overwritten")

    data_lineage = data_sub.add_parser("lineage", help="Trace authoritative ML Lab provenance for a CSV/TSV dataset")
    data_lineage.add_argument("path", help="Dataset path to trace back through recorded ML Lab transformations")
    data_lineage.add_argument("--max-depth", type=int, default=None, help="Optional maximum recorded transformation depth (default: complete lineage)")
    data_lineage.add_argument("--output", default=None, help="Optional JSON destination for the lineage artifact")

    ui = sub.add_parser("ui", help="Start the optional standalone ML Lab web UI")
    ui.add_argument("--host", default="127.0.0.1", help="Bind address; defaults to local-only 127.0.0.1")
    ui.add_argument("--port", type=int, default=5055)
    ui.add_argument("--debug", action="store_true")
    ui.add_argument("--experimental", action="store_true", help="Expose the experimental UI section")

    rbm_train = sub.add_parser("rbm-train", help="Train a stable RBM with CD-k")
    rbm_train.add_argument("csv", nargs="+", help="CSV file(s) containing numeric visible features")
    rbm_train.add_argument("--exclude", nargs="*", default=[], help="Columns to exclude before RBM training")
    rbm_train.add_argument("--family", choices=["bernoulli", "bern", "gaussian", "gauss", "student_t_poe", "stud_t", "stpoe"], default="bernoulli")
    rbm_train.add_argument("--hidden-dim", type=int, default=8)
    rbm_train.add_argument("--sharpness", type=float, default=1.0)
    rbm_train.add_argument("--dropout", type=float, default=0.0)
    rbm_train.add_argument("--epochs", type=int, default=100)
    rbm_train.add_argument("--batch-size", type=int, default=32)
    rbm_train.add_argument("--learning-rate", type=float, default=1e-2)
    rbm_train.add_argument("--gibbs-steps", type=int, default=1)
    rbm_train.add_argument("--num-chains", type=int, default=1)
    rbm_train.add_argument("--persistent", action="store_true")
    rbm_train.add_argument("--momentum", type=float, default=0.5)
    rbm_train.add_argument("--weight-decay", type=float, default=0.0)
    rbm_train.add_argument("--distribution-metrics", action=argparse.BooleanOptionalAction, default=True)
    rbm_train.add_argument("--distribution-interval", type=int, default=25)
    rbm_train.add_argument("--normalized-likelihood", action="store_true")
    rbm_train.add_argument("--likelihood-schedule", choices=["hybrid", "interval", "logarithmic", "final_only"], default="hybrid")
    rbm_train.add_argument("--likelihood-interval", type=int, default=250)
    rbm_train.add_argument("--partition-samples", type=int, default=512)
    rbm_train.add_argument("--model-selection", action="store_true")
    rbm_train.add_argument("--selection-metric", choices=["energy_gap_abs", "reconstruction_error", "cd_objective"], default="energy_gap_abs")
    rbm_train.add_argument("--patience", type=int, default=25)
    rbm_train.add_argument("--random-state", type=int, default=42)
    rbm_train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    rbm_train.add_argument("--output", default="analysis/rbm")

    classify = sub.add_parser("classify", help="Run classification model selection")
    classify.add_argument("csv", nargs="+", help="CSV file(s) containing features and a label column")
    classify.add_argument("--label", default="label")
    classify.add_argument("--algorithms", nargs="+", default=["rf", "hgbc", "lda", "qda", "ridge"])
    classify.add_argument("--test-size", type=float, default=0.2)
    classify.add_argument("--cv", type=int, default=5)
    classify.add_argument("--scoring", default="accuracy")
    classify.add_argument("--scaling", choices=["auto", "none", "standard", "minmax", "robust"], default="auto")
    classify.add_argument("--n-jobs", type=int, default=-1)
    classify.add_argument("--random-state", type=int, default=42)
    classify.add_argument("--output", default="analysis/classification")

    regress = sub.add_parser("regress", help="Run regression model selection")
    regress.add_argument("csv", nargs="+", help="CSV file(s) containing features and target column(s)")
    regress.add_argument("--target", nargs="+", default=["target"], help="One or more numeric target columns")
    regress.add_argument("--algorithms", nargs="+", default=["ridge", "random_forest", "extra_trees", "svr", "knn"])
    regress.add_argument("--test-size", type=float, default=0.2)
    regress.add_argument("--cv", type=int, default=5)
    regress.add_argument("--scoring", default="neg_root_mean_squared_error")
    regress.add_argument("--scaling", choices=["auto", "none", "standard", "minmax", "robust"], default="auto")
    regress.add_argument("--n-jobs", type=int, default=-1)
    regress.add_argument("--random-state", type=int, default=42)
    regress.add_argument("--output", default="analysis/regression")

    cluster = sub.add_parser("cluster", help="Run clustering candidate search/evaluation")
    cluster.add_argument("csv", nargs="+", help="CSV file(s) containing feature columns")
    cluster.add_argument("--label", default=None, help="Optional external-validation label column")
    cluster.add_argument("--algorithms", nargs="+", default=["kmeans", "agglomerative", "spectral", "birch", "gmm"])
    cluster.add_argument("--selection-metric", choices=["silhouette", "calinski_harabasz", "davies_bouldin", "stability"], default="silhouette")
    cluster.add_argument("--repeats", type=int, default=3)
    cluster.add_argument("--no-stability-analysis", action="store_true", help="Skip repeat-assignment/consensus artifacts for the selected candidate")
    cluster.add_argument("--include-noise-in-stability", action="store_true", help="Treat -1 noise labels as ordinary labels when computing repeat and cross-algorithm agreement")
    cluster.add_argument("--scaling", choices=["auto", "none", "standard", "minmax", "robust"], default="auto")
    cluster.add_argument("--random-state", type=int, default=42)
    cluster.add_argument("--output", default="analysis/clustering")

    represent = sub.add_parser("represent", help="Create a lower-dimensional representation or reconstruction")
    represent.add_argument("csv", nargs="+", help="CSV file(s) containing numeric features")
    represent.add_argument("--exclude", nargs="*", default=[], help="Columns to exclude before representation")
    represent.add_argument("--method", choices=["pca", "mlp_autoencoder", "transformer_autoencoder"], default="pca")
    represent.add_argument("--components", type=int, default=2, help="PCA component count")
    represent.add_argument("--latent-dim", type=int, default=8, help="MLP autoencoder latent dimension")
    represent.add_argument("--hidden-dims", nargs="+", type=int, default=[64, 32])
    represent.add_argument("--activation", choices=["relu", "gelu", "tanh", "leaky_relu"], default="relu")
    represent.add_argument("--dropout", type=float, default=0.0)
    represent.add_argument("--epochs", type=int, default=100)
    represent.add_argument("--batch-size", type=int, default=64)
    represent.add_argument("--learning-rate", type=float, default=1e-3)
    represent.add_argument("--validation-fraction", type=float, default=0.1)
    represent.add_argument("--patience", type=int, default=15)
    represent.add_argument("--scaling", choices=["none", "standard", "minmax", "robust"], default="standard")
    represent.add_argument("--random-state", type=int, default=42)
    represent.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    represent.add_argument("--checkpoint-path", default=None, help="Optional best-model checkpoint path for neural representation runs")
    represent.add_argument("--token-width", type=int, default=1, help="Adjacent feature count per Transformer token for 2-D input")
    represent.add_argument("--model-dim", type=int, default=64, help="Transformer embedding dimension")
    represent.add_argument("--nhead", type=int, default=4, help="Transformer attention heads")
    represent.add_argument("--encoder-layers", type=int, default=2)
    represent.add_argument("--decoder-layers", type=int, default=2)
    represent.add_argument("--feedforward-dim", type=int, default=128)
    represent.add_argument("--transformer-activation", choices=["relu", "gelu"], default="gelu")
    represent.add_argument("--max-tokens", type=int, default=1024)
    represent.add_argument("--output-activation", choices=["none", "sigmoid", "tanh"], default="none")
    represent.add_argument("--output", default="analysis/representation")

    gan = sub.add_parser("gan", help="Train a generic GAN and generate synthetic numeric samples")
    gan.add_argument("csv", nargs="+", help="CSV file(s) containing numeric features")
    gan.add_argument("--exclude", nargs="*", default=[], help="Columns to exclude before GAN training")
    gan.add_argument("--generator", choices=["mlp", "transformer"], default="mlp")
    gan.add_argument("--discriminator", choices=["mlp", "transformer"], default="mlp")
    gan.add_argument("--latent-dim", type=int, default=32)
    gan.add_argument("--generator-hidden-dims", nargs="+", type=int, default=[64, 128])
    gan.add_argument("--discriminator-hidden-dims", nargs="+", type=int, default=[128, 64])
    gan.add_argument("--dropout", type=float, default=0.0)
    gan.add_argument("--output-activation", choices=["none", "sigmoid", "tanh"], default="none")
    gan.add_argument("--token-width", type=int, default=4)
    gan.add_argument("--model-dim", type=int, default=64)
    gan.add_argument("--nhead", type=int, default=4)
    gan.add_argument("--transformer-layers", type=int, default=2)
    gan.add_argument("--feedforward-dim", type=int, default=128)
    gan.add_argument("--epochs", type=int, default=100)
    gan.add_argument("--batch-size", type=int, default=64)
    gan.add_argument("--learning-rate", type=float, default=2e-4)
    gan.add_argument("--generator-learning-rate", type=float, default=None)
    gan.add_argument("--discriminator-learning-rate", type=float, default=None)
    gan.add_argument("--generator-steps", type=int, default=1)
    gan.add_argument("--discriminator-steps", type=int, default=1)
    gan.add_argument("--real-label-smoothing", type=float, default=0.0)
    gan.add_argument("--scaling", choices=["none", "standard", "minmax", "robust"], default="standard")
    gan.add_argument("--sample-count", type=int, default=None)
    gan.add_argument("--random-state", type=int, default=42)
    gan.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    gan.add_argument("--checkpoint-path", default=None)
    gan.add_argument("--output", default="analysis/gan")

    experimental = sub.add_parser("experimental", help="Inspect or run isolated experimental modules")
    experimental_sub = experimental.add_subparsers(dest="experimental_command", required=True)
    experimental_list = experimental_sub.add_parser("list", help="List experimental module manifests without importing them")
    experimental_list.add_argument("--status", default=None)
    experimental_list.add_argument("--capability", default=None)
    experimental_info = experimental_sub.add_parser("info", help="Show one experimental module manifest")
    experimental_info.add_argument("experiment_id")
    experimental_run = experimental_sub.add_parser("run", help="Run an explicitly selected experimental entrypoint")
    experimental_run.add_argument("experiment_id")
    experimental_run.add_argument("--kwargs-json", default="{}", help="JSON object passed as keyword arguments")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list-estimators":
        for spec in list_estimators(args.task):
            print(f"{spec.task:14s} {spec.id:20s} {spec.name}")
        return 0

    if args.command == "list-rbms":
        for spec in energy_based.rbm.list_families():
            aliases = ",".join(spec.aliases) or "-"
            print(f"{spec.id:20s} {spec.visible_distribution:24s} {aliases:18s} {spec.name}")
        return 0

    if args.command == "list-energy-training":
        for spec in energy_based.training.list_schemes():
            print(f"{spec.id:16s} {spec.name}")
        return 0

    if args.command == "list-optimizers":
        for name in optimization.available_optimizers():
            print(name)
        return 0

    if args.command == "data":
        if args.data_command == "import-analysis":
            from ml_lab.structured.adapters import AnalysisExport
            from ml_lab.structured import StructuredContractError
            try:
                package = AnalysisExport.load(args.archive, allow_historical=args.allow_historical)
                receipt = package.export_to(args.output, lenses=args.lens)
            except (StructuredContractError, OSError) as exc:
                print("Analysis import rejected: " + str(exc))
                return 2
            print(json.dumps(receipt, indent=2))
            return 0
        if args.data_command == "xml-collection-inventory":
            inventory = data.inventory_xml_collection(
                args.directory,
                recursive=args.recursive,
                include_hidden=args.include_hidden,
                include_globs=args.include_glob or ("*.xml",),
                exclude_globs=args.exclude_glob,
                max_files=args.max_files,
                max_entries=args.max_entries,
                max_total_bytes=args.max_total_bytes,
                max_file_bytes=args.max_file_bytes,
            )
            destination = data.save_xml_collection_inventory(inventory, args.output)
            summary = inventory.to_record()["summary"]
            print(f"XML collection inventory written to: {destination}")
            print(f"files={summary['file_count']} parsed={summary['parsed_file_count']} failed={summary['failed_file_count']}")
            print("Similarity and consolidation are not performed in XML-C1.")
            return 0

        if args.data_command == "xml-collection-compare":
            inventory = data.inventory_xml_collection(
                args.directory, recursive=args.recursive, include_hidden=args.include_hidden,
                include_globs=args.include_glob or ("*.xml",),
                exclude_globs=args.exclude_glob,
                max_files=args.max_files, max_entries=args.max_entries,
                max_total_bytes=args.max_total_bytes, max_file_bytes=args.max_file_bytes,
            )
            comparison = data.compare_xml_collection(
                inventory, minimum_similarity=args.minimum_similarity,
                max_file_bytes=args.max_file_bytes,
                max_unique_paths=args.max_unique_paths,
            )
            destination = data.save_xml_collection_comparison(comparison, args.output)
            summary = comparison.to_record()["summary"]
            print(f"XML collection similarity report written to: {destination}")
            print(f"compared={summary['compared_source_count']} excluded={summary['excluded_source_count']} "
                  f"pairs={summary['pair_count']} groups={summary['group_count']}")
            print("Results are advisory; no files were merged or made tabular.")
            return 0

        if args.data_command == "inspect":
            inventory = data.inspect_paths(
                args.paths,
                recursive=args.recursive,
                include_hidden=args.include_hidden,
                preview_rows=args.preview_rows,
            )
            output = data.save_inventory(inventory, args.output)
            summary = inventory.to_record()["summary"]
            print(f"Inventory written to: {output}")
            print(
                f"files={summary['discovered_file_count']} "
                f"supported={summary['supported_file_count']} "
                f"parsed={summary['parsed_file_count']} "
                f"partial={summary['partial_file_count']} "
                f"failed={summary['failed_file_count']}"
            )
            for warning in inventory.warnings:
                print(f"warning: {warning}")
            return 0

        if args.data_command == "profile":
            profile = data.profile_paths(
                args.paths,
                recursive=args.recursive,
                include_hidden=args.include_hidden,
                preview_rows=args.preview_rows,
                max_rows=None if args.max_rows == 0 else args.max_rows,
                relationship_rows=args.relationship_rows,
                max_relationship_columns=args.max_relationship_columns or None,
                max_relationship_pairs=args.max_relationship_pairs,
                outlier_iqr_multiplier=args.outlier_iqr_multiplier,
                random_state=args.random_state,
            )
            output = data.save_profile(profile, args.output)
            payload = profile.to_record()
            print(f"Profile written to: {output}")
            print(
                f"profiles={payload['summary']['profile_count']} "
                f"files={payload['summary']['inventory_file_count']} "
                f"supported={payload['summary']['supported_file_count']}"
            )
            for warning in profile.warnings:
                print(f"warning: {warning}")
            return 0

        if args.data_command == "compare":
            result = data.compare_paths(
                args.paths,
                recursive=args.recursive,
                include_hidden=args.include_hidden,
                max_pairs=None if args.max_pairs == 0 else args.max_pairs,
            )
            output = data.save_comparison(result, args.output)
            summary = result["summary"]
            print(f"Comparison written to: {output}")
            print(
                f"datasets={summary['dataset_count']} "
                f"pairs={summary['compared_pair_count']}/{summary['possible_pair_count']} "
                f"truncated={summary['truncated']}"
            )
            return 0

        if args.data_command == "lineage":
            lineage = data.trace_lineage(args.path, max_depth=args.max_depth)
            if args.output:
                output = data.save_lineage(lineage, args.output)
                print(f"Lineage written to: {output}")
            print(
                f"status={lineage['status']} events={lineage['event_count']} "
                f"valid={lineage['chain_valid']} authoritative={lineage['authoritative']}"
            )
            print(f"root={lineage['root']['path']}")
            print(f"target={lineage['target']['path']}")
            for warning in lineage["warnings"]:
                print(f"warning: {warning}")
            if not args.output:
                print(json.dumps(to_jsonable(lineage), indent=2, sort_keys=True))
            return 0

        if args.data_command == "transform":
            recipe = data.load_recipe(args.recipe)
            if args.preview:
                payload = data.preview_transformation(args.source, recipe, preview_rows=args.preview_rows)
                print(json.dumps(to_jsonable(payload), indent=2, sort_keys=True))
                return 0
            payload = data.apply_transformation(
                args.source,
                recipe,
                output=args.output,
                overwrite=args.overwrite,
                preview_rows=args.preview_rows,
            )
            print(f"Derived dataset written to: {payload['derived']['path']}")
            print(f"Recipe written to: {payload['recipe_path']}")
            print(f"Manifest written to: {payload['manifest_path']}")
            print(f"Provenance written to: {payload['provenance']['path']}")
            print(
                f"rows={payload['source']['rows']}->{payload['derived']['rows']} "
                f"columns={payload['source']['columns']}->{payload['derived']['columns']}"
            )
            return 0

    if args.command == "ui":
        try:
            from ml_lab.ui.app import run_server
            run_server(
                host=args.host,
                port=args.port,
                debug=args.debug,
                enable_experimental=args.experimental,
            )
        except RuntimeError as exc:
            print(str(exc))
            return 2
        return 0

    if args.command == "rbm-train":
        from ml_lab.energy_based.training import (
            BestModelSelectionConfig,
            CDKTrainingConfig,
            DistributionMonitoringConfig,
            PartitionMonitoringConfig,
        )
        from ml_lab.energy_based.training.data import load_csv_features

        X = load_csv_features(args.csv, exclude_columns=args.exclude)
        result = energy_based.training.run(
            X,
            family=args.family,
            hidden_dim=args.hidden_dim,
            model_config={"sharpness": args.sharpness, "dropout": args.dropout},
            training_config=CDKTrainingConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                gibbs_steps=args.gibbs_steps,
                num_chains=args.num_chains,
                persistent=args.persistent,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                random_state=args.random_state,
                device=args.device,
                model_selection=BestModelSelectionConfig(
                    enabled=args.model_selection,
                    metric=args.selection_metric,
                    patience=args.patience,
                ),
                distribution_monitoring=DistributionMonitoringConfig(
                    enabled=args.distribution_metrics,
                    interval=args.distribution_interval,
                ),
                partition_monitoring=PartitionMonitoringConfig(
                    enabled=args.normalized_likelihood,
                    schedule=args.likelihood_schedule,
                    interval=args.likelihood_interval,
                    sample_count=args.partition_samples,
                ),
            ),
            verbose=True,
        )
        output = save_rbm_training_result(result, args.output)
        print(f"Results written to: {output}")
        print(
            f"family={result.model.family} stop={result.stop_reason} "
            f"recon={result.metrics['reconstruction_error']:.6g} "
            f"energy_gap={result.metrics['energy_gap']:.6g}"
        )
        return 0

    if args.command == "experimental":
        from ml_lab.experimental import get_manifest, list_experiments, run_experiment

        if args.experimental_command == "list":
            for manifest in list_experiments(status=args.status, capability=args.capability):
                capabilities = ",".join(manifest.capabilities) or "-"
                print(f"{manifest.id:28s} {manifest.status:12s} {capabilities:28s} {manifest.name}")
            return 0
        if args.experimental_command == "info":
            print(json.dumps(to_jsonable(get_manifest(args.experiment_id).to_record()), indent=2, sort_keys=True))
            return 0
        kwargs = json.loads(args.kwargs_json)
        if not isinstance(kwargs, dict):
            raise SystemExit("--kwargs-json must decode to a JSON object")
        result = run_experiment(args.experiment_id, **kwargs)
        print(json.dumps(to_jsonable(result), indent=2, sort_keys=True))
        return 0

    if args.command == "classify":
        X, y = classification.load_csv_dataset(args.csv, label_column=args.label)
        config = classification.ClassificationSearchConfig(
            cv_folds=args.cv,
            scoring=args.scoring,
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            scaling=args.scaling,
        )
        results = classification.run(
            X,
            y,
            estimators=args.algorithms,
            config=config,
            test_size=args.test_size,
            label_name=args.label,
        )
        output = save_classification_results(results, args.output)
        print(f"Results written to: {output}")
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank:2d}. {result.estimator_id:16s} "
                f"CV={result.best_cv_score:.4f} accuracy={result.metrics['accuracy']:.4f}"
            )
        return 0

    if args.command == "represent":
        X = representation.load_csv_features(args.csv, exclude_columns=args.exclude)
        if args.method == "pca":
            result = representation.pca(
                X,
                config=representation.PCARepresentationConfig(
                    n_components=args.components,
                    scaling=args.scaling,
                    random_state=args.random_state,
                ),
            )
        elif args.method == "mlp_autoencoder":
            result = representation.autoencode(
                X,
                model_config=representation.MLPAutoencoderConfig(
                    hidden_dims=tuple(args.hidden_dims),
                    latent_dim=args.latent_dim,
                    activation=args.activation,
                    output_activation=args.output_activation,
                    dropout=args.dropout,
                ),
                training_config=representation.AutoencoderTrainingConfig(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    validation_fraction=args.validation_fraction,
                    patience=args.patience,
                    scaling=args.scaling,
                    random_state=args.random_state,
                    device=args.device,
                    checkpoint_path=args.checkpoint_path,
                ),
            )
        else:
            result = representation.transformer_autoencode(
                X,
                model_config=representation.TransformerAutoencoderConfig(
                    token_width=args.token_width,
                    model_dim=args.model_dim,
                    latent_dim=args.latent_dim,
                    nhead=args.nhead,
                    encoder_layers=args.encoder_layers,
                    decoder_layers=args.decoder_layers,
                    feedforward_dim=args.feedforward_dim,
                    dropout=args.dropout,
                    transformer_activation=args.transformer_activation,
                    output_activation=args.output_activation,
                    max_tokens=args.max_tokens,
                ),
                training_config=representation.AutoencoderTrainingConfig(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    validation_fraction=args.validation_fraction,
                    patience=args.patience,
                    scaling=args.scaling,
                    random_state=args.random_state,
                    device=args.device,
                    checkpoint_path=args.checkpoint_path,
                ),
            )
        output = save_representation_result(result, args.output)
        print(f"Results written to: {output}")
        print(
            f"method={result.method} latent_shape={tuple(result.latent.shape)} "
            f"RMSE={result.metrics['rmse']:.6f} MAE={result.metrics['mae']:.6f}"
        )
        return 0

    if args.command == "gan":
        X = generative.gan.load_csv_features(args.csv, exclude_columns=args.exclude)
        result = generative.gan.run(
            X,
            model_config=generative.gan.GANModelConfig(
                latent_dim=args.latent_dim,
                generator_type=args.generator,
                discriminator_type=args.discriminator,
                generator_hidden_dims=tuple(args.generator_hidden_dims),
                discriminator_hidden_dims=tuple(args.discriminator_hidden_dims),
                dropout=args.dropout,
                output_activation=args.output_activation,
                token_width=args.token_width,
                model_dim=args.model_dim,
                nhead=args.nhead,
                transformer_layers=args.transformer_layers,
                feedforward_dim=args.feedforward_dim,
            ),
            training_config=generative.gan.GANTrainingConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                generator_learning_rate=args.generator_learning_rate,
                discriminator_learning_rate=args.discriminator_learning_rate,
                generator_steps=args.generator_steps,
                discriminator_steps=args.discriminator_steps,
                real_label_smoothing=args.real_label_smoothing,
                scaling=args.scaling,
                generated_sample_count=args.sample_count,
                random_state=args.random_state,
                device=args.device,
                checkpoint_path=args.checkpoint_path,
            ),
        )
        output = save_gan_result(result, args.output)
        print(f"Results written to: {output}")
        print(
            f"generator={args.generator} discriminator={args.discriminator} "
            f"generated={len(result.generated_samples)} "
            f"W1={result.metrics['featurewise_wasserstein_mean']:.6f}"
        )
        return 0

    if args.command == "regress":
        X, y = regression.load_csv_dataset(args.csv, target_columns=args.target)
        config = regression.RegressionSearchConfig(
            cv_folds=args.cv,
            scoring=args.scoring,
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            scaling=args.scaling,
        )
        results = regression.run(
            X,
            y,
            estimators=args.algorithms,
            config=config,
            test_size=args.test_size,
            target_names=args.target,
        )
        output = save_regression_results(results, args.output)
        print(f"Results written to: {output}")
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank:2d}. {result.estimator_id:20s} "
                f"CV={result.best_cv_score:.4f} RMSE={result.metrics['rmse']:.4f} "
                f"R2={result.metrics['r2']:.4f}"
            )
        return 0

    X, y_true = clustering.load_csv_dataset(args.csv, label_column=args.label)
    config = clustering.ClusteringSearchConfig(
        selection_metric=args.selection_metric,
        repeats=args.repeats,
        random_state=args.random_state,
        scaling=args.scaling,
        stability_analysis=not args.no_stability_analysis,
        stability_ignore_noise=not args.include_noise_in_stability,
    )
    results = clustering.run(X, estimators=args.algorithms, config=config, y_true=y_true)
    output = save_clustering_results(
        results,
        args.output,
        agreement_ignore_noise=not args.include_noise_in_stability,
    )
    print(f"Results written to: {output}")
    for rank, result in enumerate(results, start=1):
        display_score = result.metrics.get(args.selection_metric) if args.selection_metric != "stability" else result.stability
        repeat_note = ""
        if result.stability_analysis is not None:
            repeat_note = (
                f" repeat_ARI={result.stability_analysis.adjusted_rand_mean} "
                f"consensus={result.stability_analysis.consensus_consistency}"
            )
        print(f"{rank:2d}. {result.estimator_id:20s} {args.selection_metric}={display_score}{repeat_note}")
    if len(results) > 1:
        agreement = clustering.analyze_agreement(
            results,
            ignore_noise=not args.include_noise_in_stability,
        )
        print(f"Cross-algorithm mean ARI: {agreement.summary_record()['mean_adjusted_rand']}")
    return 0
