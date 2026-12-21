"""Project file browser containment and filtering."""
import pytest

flask = pytest.importorskip("flask")


def test_project_browser_is_scoped(tmp_path):
    from ml_lab.ui import create_ui_blueprint

    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "data.csv").write_text("a,b\n1,2\n")
    (tmp_path / "folder" / "other.xml").write_text("<x/>")
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir(exist_ok=True)
    (tmp_path / "escape").symlink_to(outside, target_is_directory=True)
    app = flask.Flask(__name__)
    app.register_blueprint(create_ui_blueprint(name="ml", experiment_project_root=tmp_path),
                           url_prefix="/ml")
    client = app.test_client()
    url = "/ml/api/project-file-browser"
    root = client.get(url).get_json()
    assert root["root"] == str(tmp_path)
    assert root["parent"] is None
    assert "escape" not in [item["name"] for item in root["entries"]]
    result = client.get(url, query_string={"directory": "folder", "extensions": "csv"}).get_json()
    assert [item["name"] for item in result["entries"]] == ["data.csv"]
    assert result["parent"] == str(tmp_path)
    assert client.get(url, query_string={"directory": str(outside)}).status_code == 400
    assert client.get(url, query_string={"directory": "escape"}).status_code == 400
