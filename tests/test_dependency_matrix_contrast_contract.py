"""Both association matrices opt into the shared presentation contract."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'src/ml_lab/ui/static'
TEMPLATES = ROOT / 'src/ml_lab/ui/templates/ml_lab_ui'


def test_dependency_matrix_uses_shared_palette_and_semantic_labels():
    html = (TEMPLATES / 'workbench_feature_profiling.html').read_text()
    assert 'readonly_matrix.css' in html
    assert 'pah-readonly-matrix-scroll' in html
    assert 'pah-matrix-label' in html
    assert 'title="{{ row.name }}"' in html and 'title="{{ name }}"' in html
    assert 'mlwb-dep-cell mlwb-dep-' in html  # Existing selection contract
    assert 'data-strength="{{ cell.strength }}"' in html
    assert 'data-matrix-state=' in html and 'data-matrix-palette=' in html
    js = (STATIC / 'ml_lab_feature_profiling.js').read_text()
    assert 'td.dataset.matrixPalette' in js and 'td.dataset.matrixState' in js


def test_whole_network_matrix_uses_same_palette_and_preserves_graph_contract():
    html = (TEMPLATES / 'workbench_structured.html').read_text()
    assert 'readonly_matrix.css' in html and 'pah-readonly-matrix-scroll' in html
    js = (STATIC / 'ml_lab_structured_network.js').read_text()
    assert 'mountReadonlyMatrix' in js and 'describeCell(a,b)' in js
    assert 'readonly_matrix.mjs' in html and 'data-shared-matrix-url' in html
    from pah_shared import static_asset
    shared = static_asset('readonly_matrix.mjs').read_text()
    assert 'pah-matrix-value' in shared and 'cell.dataset.matrixState' in shared
    assert 'span.textContent = name; cell.title = name' in shared
    assert 'data.tone' not in js and 'button.dataset.tone' not in js
    assert 'Math.max(0.00001, ...pairs' not in js
    css = (STATIC / 'ml_lab_workbench.css').read_text()
    assert '--pah-ig-text: #17324d' in css and 'paint-order: stroke;' in css
    assert 'pah-readonly-matrix' in (STATIC / 'ml_lab_tables.js').read_text()
