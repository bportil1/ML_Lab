"""Local, explicit file-based comment exploration and verified archive download."""
import hashlib
import io
from pathlib import Path
import zipfile

from flask import render_template, request, send_file

from ml_lab.structured import StructuredContractError
from ml_lab.structured.adapters import AnalysisExport
from ml_lab.test_comment_links import comment_bundle, link_comments, export_snapshot_comments


def install_test_comment_routes(blueprint, *, context_reader, project_root):
    @blueprint.route("/workbench/test-comments", methods=["GET", "POST"])
    def test_comment_workbench():
        report = error = provenance = None
        active = context_reader().get("active_dataset")
        active = active if active and str(active.get("path", "")).lower().endswith(".csv") else None
        if request.method == "POST":
            try:
                action = request.form.get("action")
                if action in ("verify", "download", "export_comments"):
                    upload = request.files.get("archive")
                    if not upload or not upload.filename:
                        raise ValueError("Choose a local Code Analyzer ZIP.")
                    raw = upload.read()
                    allow = request.form.get("allow_historical") == "yes"
                    package = AnalysisExport.load(raw, allow_historical=allow)
                    provenance = package.provenance()
                    if action == "download":
                        return _download(raw, "verified-analysis.zip", "application/zip")
                    if action == "export_comments":
                        report = export_snapshot_comments(io.BytesIO(raw), allow_historical=allow)
                        return _download(_json(report), "atlas-comments.json", "application/json")
                elif action in ("link", "download_links"):
                    comments = request.files.get("comments")
                    tests = request.files.get("tests")
                    column = request.form.get("column", "").strip()
                    use_active = request.form.get("use_active") == "yes"
                    if not comments or not comments.filename or not column:
                        raise ValueError("Choose comments and the test-list column.")
                    if use_active:
                        if not active:
                            raise ValueError("No verified active CSV is available.")
                        root = Path(project_root).resolve()
                        path = (root / active["path"]).resolve()
                        if not path.is_relative_to(root):
                            raise ValueError("Active CSV is outside the project.")
                        test_bytes = path.read_bytes()
                        if hashlib.sha256(test_bytes).hexdigest() != active["sha256"]:
                            raise ValueError("Active CSV changed. Select it again before linking.")
                    else:
                        if not tests or not tests.filename:
                            raise ValueError("Choose a test CSV or explicitly use the active CSV.")
                        test_bytes = tests.read()
                    suffix = Path(comments.filename).suffix.lower()
                    if suffix not in (".json", ".jsonl", ".csv", ".txt"):
                        raise ValueError("Comments must be JSON, JSONL, CSV or text.")
                    records, metadata = comment_bundle(comments.read().decode("utf-8-sig"), suffix)
                    report = link_comments(records, test_bytes.decode("utf-8-sig"), column,
                                           request.form.get("children_field", "").strip() or None, metadata)
                    if action == "download_links":
                        return _download(_json(report), "test-comment-links.json", "application/json")
                else:
                    raise ValueError("Unknown action.")
            except (ValueError, OSError, KeyError, TypeError, UnicodeError, zipfile.BadZipFile) as exc:
                error = str(exc)
        from flask import make_response
        result = make_response(render_template("ml_lab_ui/test_comments.html", report=report,
                                                error=error, provenance=provenance, active=active))
        result.headers["Cache-Control"] = "no-store"
        return result


def _json(value):
    import json
    return (json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()


def _download(raw, name, mimetype):
    response = send_file(io.BytesIO(raw), mimetype=mimetype, as_attachment=True, download_name=name,
                         max_age=0)
    response.headers["Cache-Control"] = "private, no-store"
    return response
