"""Network evidence is presented on verified source bindings."""
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"


def test_network_overlay_is_revision_bound():
    network = (UI / "static/ml_lab_structured_network.js").read_text()
    graph = (UI / "static/ml_lab_structured_graph.js").read_text()
    assert "binding_contract?.verified_mappings" in network
    assert "variables.size === 1" in network
    assert "result.source_revision === sourceRevision" in network
    assert "data?.source_revision !== snapshot.view.source_revision" in graph
    assert "mlwb:network-source-overlay" in network and "mlwb:network-source-overlay" in graph


def test_pairwise_evidence_remains_exportable():
    template = (UI / "templates/ml_lab_ui/_information_network_results.html").read_text()
    assert "Complete MI/CMI pairs" in template
    assert "data-source-network-status" in (UI / "templates/ml_lab_ui/workbench_structured.html").read_text()
