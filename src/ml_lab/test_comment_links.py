"""Local ATLAS comment export and test link exploration. Standard library only.

Run this file directly for the standalone CLI. No source text is transmitted.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

SCHEMA = "ml-lab.test-comment-links@1"
ID = re.compile(r"(?<![A-Za-z0-9_])t[0-9]+(?![A-Za-z0-9_])", re.I)
GROUP = re.compile(r"\b(t[0-9]+)[ \t]+test[ \t]+group[ \t]+([A-Za-z0-9_-]+)\b", re.I)
def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _json_digest(value):
    encoder = json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)
    h = hashlib.sha256()
    for chunk in encoder.iterencode(value):
        h.update(chunk.encode('ascii'))
    return h.hexdigest()


def export_snapshot_comments(archive, allow_historical=False):
    """Read retained comment candidates without opening paths from the archive.

    Verify member hashes and the snapshot seal. This does not authenticate the
    producer or recheck live source files. The original source is never executed.
    """
    if type(allow_historical) is not bool:
        raise ValueError("Historical permission must be boolean")
    raw = archive.read() if hasattr(archive, 'read') else Path(archive).read_bytes()
    records, coverage, issues = [], [], []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("schema") != "code-analyzer.structured-export@1":
            raise ValueError("Unsupported Code Analyzer export")
        if not allow_historical and (not manifest.get("complete") or
                                     manifest.get("status", {}).get("state") != "current"):
            raise ValueError("Historical or partial export requires explicit permission")
        entries = {e["path"]: e for e in manifest["entries"]}
        if len(entries) != len(manifest["entries"]) or set(names) != {"manifest.json", *entries}:
            raise ValueError("Archive inventory mismatch")
        for name, entry in entries.items():
            h, size = hashlib.sha256(), 0
            with z.open(name) as member:
                for chunk in iter(lambda: member.read(65536), b''):
                    h.update(chunk)
                    size += len(chunk)
            if h.hexdigest() != entry["sha256"] or size != entry["bytes"]:
                raise ValueError("Archive member checksum mismatch: " + name)
        group = json.loads(z.read("snapshot.json"))
        parts = [{"kind": "section", "key": k, "sha256": _json_digest(group[k])}
                 for k in sorted(group) if k not in ("analysis_snapshot", "files")]
        parts.extend({"kind": "file", "key": str(i), "sha256": _json_digest(row)}
                     for i, row in enumerate(group["files"]))
        body = {"schema": "code-analyzer.analysis-snapshot@1", "analysis_revision": group["analysis_revision"],
                "repository_id": group["repository_id"], "selection_id": group["manifest"]["selection_id"],
                "complete": group["complete"], "atomic_snapshot": False, "parts": parts}
        if group["analysis_snapshot"] != {**body, "snapshot_id": _json_digest(body)}:
            raise ValueError("Snapshot seal mismatch")
        if any(manifest[k] != body[k] for k in ("analysis_revision", "repository_id", "selection_id", "complete", "atomic_snapshot")) or manifest["snapshot_id"] != _json_digest(body):
            raise ValueError("Manifest snapshot identity mismatch")
        for file in group["files"]:
            if not file["path"].lower().endswith(".as"):
                continue
            artifact = file.get("analysis", {}).get("snapshot", {}).get("provider_artifact", {})
            view = artifact.get("comment_export_records", artifact.get("standard_comment_records", artifact.get("comment_candidates")))
            candidates = view.get("records") if isinstance(view, dict) else None
            coverage.append({"source_id": file["source_id"], "path": file["path"],
                             "status": "available" if isinstance(candidates, list) else "unavailable",
                             "count": len(candidates) if isinstance(candidates, list) else None})
            if not isinstance(candidates, list):
                issues.append({"source_path": file["path"], "error": "No retained standard comment records"})
                continue
            for ordinal, candidate in enumerate(candidates):
                span = candidate["span"]
                records.append({"source_id": file["source_id"], "source_path": file["path"],
                                "source_sha256": file.get("source_sha256"), "ordinal": ordinal,
                                "line": span["start"]["line"], "end_line": span["end"]["line"],
                                "text": candidate["text"], "comment_record": candidate})
        if "comment_coverage" in manifest and manifest["comment_coverage"] != coverage:
            raise ValueError("Comment coverage differs from snapshot")
    return {"schema": "ml-lab.atlas-comments@1", "records": records, "issues": issues,
            "coverage": coverage, "archive_sha256": digest(raw), "snapshot_id": manifest["snapshot_id"],
            "producer_status": manifest["status"], "source_freshness_rechecked": False,
            "producer_authenticity_verified": False}


def read_comments(path):
    path = Path(path)
    return parse_comments(path.read_text(encoding="utf-8-sig"), path.suffix.lower())


def comment_bundle(raw, suffix):
    records = parse_comments(raw, suffix)
    metadata = {}
    if suffix == ".json":
        value = json.loads(raw)
        if isinstance(value, dict):
            metadata = {k: v for k, v in value.items() if k != "records"}
    return records, metadata


def parse_comments(raw, suffix):
    if suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw)))
    elif suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif suffix == ".json":
        data = json.loads(raw)
        rows = data["records"] if isinstance(data, dict) else data
    else:
        rows = [{"text": line, "line": i} for i, line in enumerate(raw.splitlines(), 1) if line.strip()]
    if not isinstance(rows, list):
        raise ValueError("Comments must be a list of records")
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Comment records must be objects")
        text = row.get("text", row.get("comment"))
        if not isinstance(text, str):
            raise ValueError("Comment records need a text or comment field")
        result.append({**row, "text": text})
    return result


def test_occurrences(csv_text, column):
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames or column not in reader.fieldnames:
        raise ValueError("Test-list column not found")
    found, issues = [], []
    for row_number, row in enumerate(reader, 1):
        try:
            value = json.loads(row[column])
            if not isinstance(value, list):
                raise ValueError("Expected a JSON list")
        except (ValueError, TypeError) as exc:
            issues.append({"row": row_number, "error": str(exc)})
            continue
        stack = [(value, [])]
        while stack:
            obj, path = stack.pop()
            if isinstance(obj, dict):
                ident = obj.get("@ID", obj.get("ID"))
                if type(ident) in (str, int):
                    label = str(ident).strip().upper()
                    if label.isdigit():
                        label = "T" + label.zfill(4)
                    if re.fullmatch(r"T[0-9]+", label):
                        found.append({"test_id": label, "row": row_number, "path": path})
                stack.extend((v, path + [k]) for k, v in reversed(list(obj.items()))
                             if isinstance(v, (dict, list)))
            elif isinstance(obj, list):
                stack.extend((v, path + [i]) for i, v in reversed(list(enumerate(obj))))
    return found, issues


def link_comments(comments, csv_text, column, children_field=None, comment_metadata=None):
    occurrences, issues = test_occurrences(csv_text, column)
    by_id = {}
    for item in occurrences:
        by_id.setdefault(item["test_id"], []).append(item)
    links, groups, mentions = [], [], []
    for index, comment in enumerate(comments):
        text = comment["text"]
        ids = sorted({m.group().upper() for m in ID.finditer(text)})
        for ident in ids:
            matches = by_id.get(ident, [])
            mentions.append({"comment_index": index, "test_id": ident, "occurrence_count": len(matches)})
            if matches:
                links.append({"comment_index": index, "test_id": ident, "occurrences": matches,
                              "relation": "text_mention_candidate"})
        for match in GROUP.finditer(text):
            ident, group = match.group(1).upper(), match.group(2)
            groups.append({"comment_index": index, "test_id": ident, "group": group,
                           "matched": ident in by_id, "text": match.group()})
    # Only the explicitly selected child field defines parent/child edges.
    by_path = {(o["row"], tuple(o["path"])): o for o in occurrences}
    group_by_type = {}
    for group in groups:
        if group["matched"]:
            group_by_type.setdefault(group["test_id"], set()).add(group["group"])
    edges = {}
    group_edges = {}
    if children_field:
        for child in occurrences:
            path = child["path"]
            if len(path) < 2 or path[-2] != children_field or type(path[-1]) is not int:
                continue
            parent = by_path.get((child["row"], tuple(path[:-2])))
            if parent is None:
                continue
            pair = (parent["test_id"], child["test_id"])
            edge = edges.setdefault(pair, {"source": pair[0], "target": pair[1], "occurrence_count": 0})
            edge["occurrence_count"] += 1
            for a in sorted(group_by_type.get(pair[0], ())):
                for b in sorted(group_by_type.get(pair[1], ())):
                    key = (a, b)
                    item = group_edges.setdefault(key, {"source": a, "target": b, "occurrence_count": 0})
                    item["occurrence_count"] += 1
    from itertools import combinations
    group_evidence = {}
    for group in groups:
        group_evidence.setdefault(group["comment_index"], set()).add(group["group"])
    interactions = [{"groups": list(pair), "comment_index": index,
                     "relation": "same_comment_cooccurrence"}
                    for index, values in group_evidence.items()
                    for pair in combinations(sorted(values), 2)]
    report = {"schema": SCHEMA, "comments": comments, "comment_metadata": comment_metadata or {}, "occurrences": occurrences,
            "group_cooccurrences": interactions, "child_field": children_field,
            "test_edges": list(edges.values()), "group_edges": list(group_edges.values()),
            "group_assignments": [{"test_id": k, "groups": sorted(v)} for k, v in sorted(group_by_type.items())],
            "mentions": mentions, "candidate_links": links, "explicit_groups": groups,
            "test_parse_issues": issues,
            "notes": ["Mentions are candidates. Group assignments require an explicit same-line phrase.",
                      "Edges use only the selected nested child field; groups may be ambiguous when a test has multiple assignments. No execution order is inferred."]}
    report["graph_views"] = comment_graph_views(report)
    return report


def comment_graph_views(report):
    """Project explicit child-field counts and candidate group assignments for display."""
    from collections import Counter
    counts = Counter(o["test_id"] for o in report["occurrences"])
    groups = Counter()
    for item in report["group_assignments"]:
        for group in item["groups"]:
            groups[group] += counts[item["test_id"]]
    revision = _json_digest([report["occurrences"], report["explicit_groups"], report["child_field"]])

    def project(kind, node_counts, edges):
        ids = {label: _json_digest([kind, label]) for label in node_counts}
        def overlay(value, unit):
            return {"status": "measured", "metrics": [{"name": "occurrence_count", "value": value,
                    "unit": unit, "estimator": "source count", "status": "measured", "support": value}]}
        nodes = [{"id": ids[label], "label": label[:240], "kind": kind} for label in sorted(ids)]
        view_edges, edge_metrics = [], {}
        for edge in edges:
            a, b = edge["source"], edge["target"]
            eid = _json_digest([kind, a, b])
            view_edges.append({"id": eid, "source": ids[a], "target": ids[b], "directed": True,
                               "kind": "selected_child_field", "label": str(edge["occurrence_count"])})
            edge_metrics[eid] = overlay(edge["occurrence_count"], "occurrences")
        return {"schema": "pah-shared.graph-view@1", "view_id": "ml-lab-comment-" + kind,
                "source_revision": revision, "graph_role": "comment_link_candidates",
                "title": "Test types" if kind == "test" else "Candidate test groups",
                "nodes": nodes, "edges": view_edges,
                "display": {"layout": "layers", "coverage": {"scope": "exhaustive",
                            "total_nodes": len(nodes), "total_edges": len(view_edges)}},
                "overlays": {"nodes": {ids[k]: overlay(v, "occurrences") for k, v in node_counts.items()},
                             "edges": edge_metrics},
                "labels": {v: k for k, v in ids.items()},
                "edge_labels": {_json_digest([kind, e["source"], e["target"]]): e for e in edges}}
    return {"tests": project("test", counts, report["test_edges"]),
            "groups": project("group", groups, report["group_edges"])}



def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("export-comments", help="Export retained ATLAS comment candidates from a local snapshot")
    e.add_argument("archive", type=Path)
    e.add_argument("--allow-historical", action="store_true")
    e.add_argument("--output", type=Path, required=True)
    l = sub.add_parser("link", help="Link a local comments file to a CSV test column")
    l.add_argument("comments", type=Path)
    l.add_argument("tests", type=Path)
    l.add_argument("--column", required=True)
    l.add_argument("--children-field", help="Explicit nested child-list field for parent/child edges")
    l.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.action == "export-comments":
            result = export_snapshot_comments(args.archive, args.allow_historical)
        else:
            comments, metadata = comment_bundle(args.comments.read_text(encoding="utf-8-sig"), args.comments.suffix.lower())
            result = link_comments(comments, args.tests.read_text(encoding="utf-8-sig"),
                                   args.column, args.children_field, metadata)

        # Exclusive creation, restrictive permissions, and no archive extraction.
        import os
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=True, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        p.exit(1, "Error: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
