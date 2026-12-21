"""Static integration checks for local operation feedback."""
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"


def test_feedback_is_loaded_and_scoped():
    base = (UI / "templates/ml_lab_ui/base.html").read_text()
    script = (UI / "static/ml_lab_operation_feedback.js").read_text()
    assert "ml_lab_operation_feedback.js" in base
    assert "ml_lab_operation_feedback.css" in base
    assert "form.closest('#mlwb-main')" in script
    assert "target.inert = state.inert" in script
    assert "event.submitter?.name === 'download'" in script


def test_preflight_is_lazy_and_graph_has_cleanup():
    base = (UI / "templates/ml_lab_ui/base.html").read_text()
    preflight = (UI / "static/ml_lab_pypique_preflight.js").read_text()
    graph = (UI / "static/ml_lab_structured_graph.js").read_text()
    assert 'class="mlwb-preflight-disclosure"' in base
    assert "disclosure.open && !loaded" in preflight
    assert "finishFeedback?.(feedbackError)" in graph
