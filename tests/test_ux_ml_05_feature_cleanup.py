"""Feature Profiling removes the unused inspectors and supports reversible exclusion."""
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"


def test_removed_sections_and_metadata_controls():
    template = (UI / "templates/ml_lab_ui/workbench_feature_profiling.html").read_text()
    for text in ("<h2>Selected feature</h2>", "<h2>Dependency matrix</h2>",
                 "<h2>Selected relationship</h2>", "<th>Zero rate</th>"):
        assert text not in template
    assert "Remove feature" in template
    assert "Removed features" in template
    assert "Restore" in template
    assert "Save role" in template
    assert "col.role != 'exclude'" in template


def test_remove_uses_existing_role_validation():
    routes = (UI / "workbench_feature_routes.py").read_text()
    assert "role='exclude' if request.form.get('remove') == '1'" in routes
    assert "expected_generation=int(generation)" in routes
