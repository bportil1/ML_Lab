"""STN-13 local benchmark for embedded test networks.

Run with python -m ml_lab.data.structured_test_benchmark --help.
Each measured operation runs in a fresh process. No network is used.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

SCHEMA = "ml-lab.structured-test-benchmark@1"
STAGES = ("source", "index", "network", "statistics", "patterns", "motifs", "attributes", "graph")
DEFAULT_RULES = [{"kind": "nested", "field": "children"}]


def write_fixture(path, rows, types, depth, fanout):
    """Stream deterministic records. Fanout adds leaf siblings to each spine node."""
    if min(rows, types, depth, fanout) < 1:
        raise ValueError("Fixture dimensions must be positive")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "test_instances"])
        for row in range(rows):
            child = None
            for level in reversed(range(depth)):
                node = {"@ID": f"{(row + level) % types:03d}",
                        "voltage": (row * 7 + level) % 240,
                        "result": "pass" if (row + level) % 7 else "fail"}
                children = [] if child is None else [child]
                children.extend({"@ID": f"{(row + level + sibling + 1) % types:03d}",
                                 "result": "pass"} for sibling in range(fanout - 1))
                if children:
                    node["children"] = children
                child = node
            writer.writerow([f"record-{row}", json.dumps([child], separators=(",", ":"))])


def _peak_rss_bytes():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports KiB. Other platforms are unspecified.
        if sys.platform == "darwin":
            return int(peak)
        if sys.platform.startswith("linux"):
            return int(peak * 1024)
    except (ImportError, OSError):
        pass
    return None


def measure(config):
    # The optional owner-only mode is for development without PAH_Shared.
    # Production mode always uses the actual Shared snapshot validator.
    from . import matrix_owner
    if config["owner_only"]:
        matrix_owner._contract = lambda: (lambda snapshot: snapshot, None)
    from .structured_test_identity import build_test_index
    from .structured_test_network import build_dataset_test_network
    from .structured_test_statistics import build_test_statistics
    from .structured_test_patterns import build_test_patterns
    from .structured_test_motifs import build_test_motifs
    from .structured_test_attributes import build_attribute_profiles
    from .structured_test_graph_view import make_test_graph_view

    if config["trace_python"]:
        import tracemalloc
        tracemalloc.start()
    phases, phase_peak_rss = {}, {}
    baseline_rss = _peak_rss_bytes()
    started = time.perf_counter()

    def phase(name, function):
        before = time.perf_counter()
        value = function()
        phases[name] = time.perf_counter() - before
        phase_peak_rss[name] = _peak_rss_bytes()
        return value

    snapshot = phase("source", lambda: matrix_owner.resolve_matrix_source(
        config["source"], header_mode=config["header_mode"],
        collection_manifest=config["collection_manifest"]))
    matches = [column for column in snapshot["columns"]
               if config["column"] in (column["id"], column["title"])]
    if len(matches) != 1:
        raise ValueError("Column must match exactly one source column ID or title")
    column = matches[0]["id"]
    stage = config["stage"]
    result = {"rows": len(snapshot["rows"]), "columns": len(snapshot["columns"]),
              "file_sha256": snapshot["source"]["file_sha256"],
              "source_revision": snapshot["source"]["revision"]}
    if stage != "source":
        index = phase("index", lambda: build_test_index(snapshot, column))
        result.update(types=len(index.types), occurrences=index.occurrence_count,
                      diagnostics=index.diagnostics)
        rules = config["rules"]
        if stage in ("network", "graph"):
            network = phase("network", lambda: build_dataset_test_network(index, rules))
            result.update(network.summary())
            if stage == "graph":
                view = phase("graph", lambda: make_test_graph_view(network))
                result.update(page_nodes=len(view["view"]["nodes"]), page_edges=len(view["view"]["edges"]),
                              graph_pages=view["page_count"])
        elif stage == "statistics":
            report = phase(stage, lambda: build_test_statistics(index, rules))
            result.update(statistic_rows=len(report["records"]))
        elif stage == "patterns":
            report = phase(stage, lambda: build_test_patterns(index, rules))
            result.update(pattern_summary=report["summary"])
        elif stage == "motifs":
            report = phase(stage, lambda: build_test_motifs(index, rules))
            result.update(motif_summary=report["summary"])
        elif stage == "attributes":
            # Profile the most frequent identified type, or report an empty summary.
            top = min(index.types, key=lambda key: (-index.types[key]["occurrence_count"], key), default=None)
            report = phase(stage, lambda: build_attribute_profiles(snapshot, index, rules,
                mode="attributes" if top else "summary", type_id=top))
            result.update(profile_attributes=report["total"], profiled_type_occurrences=
                          report["summary"]["selected_occurrences"])
    elapsed = time.perf_counter() - started
    traced_peak = None
    if config["trace_python"]:
        traced_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return {"stage": stage, "seconds": elapsed, "phase_seconds": phases,
            "baseline_peak_rss_bytes": baseline_rss, "phase_peak_rss_bytes": phase_peak_rss,
            "peak_rss_bytes": _peak_rss_bytes(), "traced_python_peak_bytes": traced_peak,
            "result": result}


def _worker():
    try:
        result = measure(json.load(sys.stdin))
        print(json.dumps({"ok": True, "measurement": result}, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


def run_measurements(config, stages, repeat, timeout):
    runs = []
    for stage in stages:
        for number in range(1, repeat + 1):
            before = time.perf_counter()
            try:
                proc = subprocess.run([sys.executable, "-m", __name__ if __name__ != "__main__"
                    else "ml_lab.data.structured_test_benchmark", "_worker"],
                    input=json.dumps({**config, "stage": stage}), text=True,
                    capture_output=True, timeout=timeout, check=False)
                try:
                    payload = json.loads(proc.stdout)
                except (ValueError, TypeError):
                    payload = {"ok": False, "error": "Worker exited without a valid report"}
                if proc.returncode and payload.get("ok"):
                    payload = {"ok": False, "error": f"Worker exited with status {proc.returncode}"}
            except subprocess.TimeoutExpired:
                payload = {"ok": False, "error": "Worker exceeded the requested timeout"}
            runs.append({"stage": stage, "repeat": number, "process_seconds": time.perf_counter() - before,
                         **payload})
    aggregates = {}
    for stage in stages:
        successful = [r["measurement"] for r in runs if r["stage"] == stage and r["ok"]]
        if successful:
            rss = [r["peak_rss_bytes"] for r in successful if r["peak_rss_bytes"] is not None]
            aggregates[stage] = {"successful_runs": len(successful),
                "median_seconds": statistics.median(r["seconds"] for r in successful),
                "max_peak_rss_bytes": max(rss) if rss else None}
    return runs, aggregates


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv == ["_worker"]:
        return _worker()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="Read an existing local CSV/TSV without modifying it")
    source.add_argument("--rows", type=int, default=None, help="Synthetic source rows (default 1000)")
    parser.add_argument("--column", default="test_instances", help="Exact column title or ID")
    parser.add_argument("--header", choices=("auto", "present", "absent"), default="present")
    parser.add_argument("--collection-manifest", type=Path)
    parser.add_argument("--types", type=int, default=32, help="Synthetic distinct test types")
    parser.add_argument("--depth", type=int, default=3, help="Synthetic spine depth")
    parser.add_argument("--fanout", type=int, default=2, help="Synthetic children per spine node")
    parser.add_argument("--rule", action="append", help='Relationship rule JSON, repeat as needed')
    parser.add_argument("--no-rules", action="store_true", help="Measure a network without links")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, help="Optional per-process timeout in seconds")
    parser.add_argument("--trace-python", action="store_true", help="Also measure Python allocations; adds overhead")
    parser.add_argument("--owner-only", action="store_true",
                        help="Skip Shared validation explicitly for development measurements")
    parser.add_argument("--output", type=Path, help="Write JSON to a new local file; never overwrites")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new file")
    if args.repeat < 1 or (args.timeout is not None and args.timeout <= 0):
        parser.error("repeat and timeout must be positive")
    if args.no_rules and args.rule:
        parser.error("--no-rules and --rule cannot be combined")
    if len(set(args.stages)) != len(args.stages):
        parser.error("stages must be unique")
    if min(args.rows if args.rows is not None else 1, args.types, args.depth, args.fanout) < 1:
        parser.error("fixture dimensions must be positive")
    if args.collection_manifest and not args.source:
        parser.error("--collection-manifest requires --source")
    try:
        rules = [] if args.no_rules else [json.loads(rule) for rule in args.rule] if args.rule else DEFAULT_RULES
    except ValueError:
        parser.error("--rule must be valid JSON")
    with tempfile.TemporaryDirectory(prefix="ml-lab-stn-benchmark-") as directory:
        path = args.source
        if path is None:
            path = Path(directory) / "synthetic.csv"
            write_fixture(path, args.rows or 1000, args.types, args.depth, args.fanout)
        config = {"source": str(path.resolve()), "column": args.column, "header_mode": args.header,
                  "collection_manifest": str(args.collection_manifest.resolve()) if args.collection_manifest else None,
                  "rules": rules, "owner_only": args.owner_only, "trace_python": args.trace_python}
        runs, aggregates = run_measurements(config, args.stages, args.repeat, args.timeout)
    revisions = {r["measurement"]["result"]["source_revision"] for r in runs if r["ok"]}
    consistent = len(revisions) <= 1
    report = {"schema": SCHEMA, "source_revision_consistent": consistent, "platform": platform.platform(), "python": platform.python_version(),
              "shared_validation": "skipped_owner_only" if args.owner_only else "enabled",
              "python_allocation_tracing": args.trace_python, "rules": rules,
              "fixture": {"kind": "local_source"} if args.source else
                  {"kind": "synthetic", "rows": args.rows or 1000, "types": args.types,
                   "depth": args.depth, "fanout": args.fanout},
              "runs": runs, "aggregates": aggregates}
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except OSError as exc:
            parser.error(f"Cannot create output: {exc}")
    else:
        sys.stdout.write(text)
    return 0 if consistent and all(run["ok"] for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
