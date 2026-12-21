"""UX-ML-01: preserve profiling navigation and load the selected profile in place."""
from pathlib import Path

import pytest

pytest.importorskip("flask")

from ml_lab.ui.workbench_navigation import SECTION_LINKS, section_for_request

UI = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"


def test_structural_uncertainty_stays_in_profiling():
    links = dict((label, args) for label, _, args in SECTION_LINKS["profiling"])
    assert links["Structural Uncertainty"]["section"] == "profiling"
    assert section_for_request("mounted.workbench_structured", {}, "profiling") == "profiling"
    assert section_for_request("mounted.workbench_structured", {}, "data") == "data"
    assert not any(endpoint == "data_lab" for _, endpoint, _ in SECTION_LINKS["profiling"])


def test_profile_autoload_is_scoped_and_explicit():
    template = (UI / "templates/ml_lab_ui/workbench_feature_profiling.html").read_text()
    script = (UI / "static/ml_lab_feature_autoload.js").read_text()
    assert 'data-feature-autoload' in template
    assert "inspect='1'" in template
    assert 'context.status == \'ready\'' in template
    assert "method: 'POST'" not in script
    assert "main.replaceChildren" in script
    assert "Retry profile" in script
