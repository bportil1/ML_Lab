"""Data cleanup retains recovery and routes analysis through profiling."""
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"
T = UI / "templates/ml_lab_ui"


def test_data_cleanup_and_recovery():
    data = (T / "data.html").read_text()
    xml = (T / "xml_workbench.html").read_text()
    recipe = (T / "xml_collection_recipe.html").read_text()
    assert ".data_compare" not in data
    assert "After extraction" not in xml
    assert "Advanced collection similarity" in xml
    assert "Reopen a saved collection recipe" in recipe


def test_artifact_workbench_owns_existing_work():
    base = (T / "base.html").read_text()
    artifacts = (T / "artifacts.html").read_text()
    assert "Artifact Workbench" in base
    assert "data-mlwb-preflight-url" not in base
    assert "data-mlwb-preflight-url" in artifacts
