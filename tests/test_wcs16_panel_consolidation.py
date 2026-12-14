"""Consolidated presentation, preserved distinct scientific operations and exports."""
import json
from pathlib import Path
from test_wcs07_shared_matrix import install_readonly_matrix

import pytest

from ml_lab.structured.network_information import analyze_observed_network
from ml_lab.ui.structured_network_view import association_view
from ml_lab.ui.structured_workbench import analyze
from test_wcs15_contextual_selectors import render, source_fixture
from test_wcs12_hierarchy_first import _renderer
from test_wcs05_collapsible_sections import page

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
STATIC = UI / 'static'


def test_one_hierarchy_workbench_for_both_legacy_sections(tmp_path):
    source, meta = source_fixture(tmp_path)
    for section in ('data', 'profiling'):
        html = render(source, meta, section)
        assert 'mlwb-structured-tabs' not in html
        assert 'Option A' not in html and 'Option B' not in html
        assert html.count('data-mlwb-shared-graph') == 1
        assert 'data-graph-auto-open' not in html
        assert html.count('data-mlwb-information-network') == 1
        assert html.index('data-mlwb-information-network') < html.index('data-mlwb-shared-graph')
        assert html.index('data-network-matrix') < html.index('data-network-association-view')
        assert html.count('id="mlwb-advanced-statistics"') == 1
        for action in ('structure', 'observations', 'variance', 'information'):
            assert f'name="action" value="{action}"' in html
        for marker in ('data-hia-context', 'data-hia-factorization-action', 'data-hia-network-action', 'data-su10-action'):
            assert marker in html
        assert 'data-mlwb-fold="workbench_structured.panel.5" data-mlwb-folded' in html
        assert '<details data-network-association-view>' in html
        assert 'name="view_revision"' in html
    # Source reports and matrix remain usable without the shared renderer.
    fallback = render(source, meta, shared_graph_available=False)
    assert 'data-mlwb-information-network' in fallback
    assert 'name="action" value="structure"' in fallback
    assert 'data-graph-auto-open' not in fallback


def test_independent_model_and_other_workflows_are_retained(tmp_path):
    source, meta = source_fixture(tmp_path)
    for section, title, actions in (
        ('representation', 'Structured transformations', ['transform']),
        ('comparison', 'Structural comparison', ['compare']),
        ('tools', 'Probabilistic graphs', ['draft', 'validate', 'fit', 'query', 'fit_query']),
    ):
        html = render(source, meta, section)
        assert f'<h1>{title}</h1>' in html
        assert 'data-mlwb-information-network' not in html
        assert 'data-graph-auto-open' not in html
        assert 'Back to Structural Uncertainty' in html
        for action in actions:
            assert f'name="action" value="{action}"' in html
    launcher = (UI/'templates/ml_lab_ui/workbench_general_ml_tools.html').read_text()
    assert 'Explicit probabilistic graphs' in launcher and "section='tools'" in launcher


def test_legacy_scientific_routes_and_complete_report(tmp_path):
    source, meta = source_fixture(tmp_path)
    for section in ('data', 'profiling'):
        result, _ = analyze(source, section, 'structure', {})
        assert result['support']['aligned_observation_rows'] == 3
    info, _ = analyze(source, 'profiling', 'information', {
        'measure': 'mutual_information', 'x': '/root', 'y': '/root/a,b'})
    assert info['status'] == 'ok'
    # No truncation of even very large scientific reports in the shared result view.
    report = {'status': 'ok', 'evidence': 'x' * 130001 + '<&>complete'}
    html = render(source, meta, 'profiling', report=report)
    assert 'x' * 130001 + '&lt;&amp;&gt;complete' in html
    assert 'data-structured-report-download' in html
    assert 'Display shortened' not in html


def test_matrix_first_and_lazy_actual_association_view(page, tmp_path):
    page.set_default_timeout(5000)
    source, meta = source_fixture(tmp_path)
    report = analyze_observed_network(source, min_samples=2)
    revision = 'sha256:' + meta['sha256']
    result = {'source_revision': revision, 'report': report,
              'view': association_view(report, source_revision=revision)}
    page.set_content(render(source, meta))
    page.evaluate('''({result,shared}) => {
      const panel=document.querySelector('[data-mlwb-information-network]');
      panel.dataset.sharedGraphUrl=URL.createObjectURL(new Blob([
        'globalThis.associationImports=(globalThis.associationImports||0)+1;\\n',shared],{type:'text/javascript'}));
      window.calls=0;
      window.fetch=async()=>{window.calls++;return {ok:true,json:async()=>result}};
      const original=URL.createObjectURL.bind(URL);
      URL.createObjectURL=blob=>{if(blob.type==='application/json')window.exported=blob.text().then(JSON.parse);return original(blob)};
      HTMLAnchorElement.prototype.click=function(){};
    }''', {'result': result, 'shared': _renderer().read_text()})
    install_readonly_matrix(page)
    page.add_script_tag(content=(STATIC/'ml_lab_structured_network.js').read_text())
    assert page.evaluate('calls') == 0
    page.locator('[data-network-action=compute]').click()
    page.wait_for_function('document.querySelectorAll("[data-network-matrix] td").length===25')
    assert page.evaluate('calls') == 1
    assert page.evaluate('window.associationImports||0') == 0
    assert not page.locator('[data-network-association-view]').evaluate('(el)=>el.open')
    page.locator('[data-network-matrix] td button').nth(1).click()
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['record_type'] == 'empirical_association'
    page.locator('[data-network-action=export]').click()
    assert page.evaluate('exported')['report'] == report
    page.locator('[data-network-association-view] summary').click()
    page.wait_for_function('window.associationImports===1 && !document.querySelector("[data-network-graph-controls]").hidden')
    assert page.evaluate('calls') == 1
    # UI-12F: when the installed source has the workbench API, the existing
    # graph uses its canonical controls without losing the scientific report.
    if 'export function mountInteractiveGraphWorkbench' in _renderer().read_text():
        shell = page.locator('[data-network-surface] .pah-ig-workbench')
        assert shell.count() == 1
        assert shell.get_by_role('button', name='Progressive viewport').is_visible()
        assert shell.get_by_role('button', name='Export supplied graph SVG').is_visible()
        assert not page.locator('[data-network-action=fit]').is_visible()
        assert page.locator('[data-network-action=clear]').is_visible()
        shell.get_by_role('button', name='Progressive viewport').click()
        assert page.locator('[data-network-matrix] td').count() == 25
        assert page.evaluate('calls') == 1
    page.locator('[data-network-association-view] summary').click()
    assert page.locator('[data-network-matrix] td').count() == 25
    assert page.locator('[data-network-action=export]').is_enabled()
    assert page.evaluate('calls') == 1


def test_report_export_does_not_recompute(page, tmp_path):
    page.set_default_timeout(5000)
    source, meta = source_fixture(tmp_path)
    report = {'status':'ok','long':'a'*130001+'<&>complete'}
    page.set_content(render(source,meta,'profiling',report=report))
    page.evaluate('''() => {
      window.requests=0; window.fetch=()=>{window.requests++;throw new Error('not allowed')};
      const original=URL.createObjectURL.bind(URL);
      URL.createObjectURL=blob=>{window.exported=blob.text().then(JSON.parse);return original(blob)};
      HTMLAnchorElement.prototype.click=function(){};
    }''')
    page.add_script_tag(content=(STATIC/'ml_lab_structured_selectors.js').read_text())
    page.locator('[data-structured-report-download]').click()
    assert page.evaluate('exported') == report
    assert page.evaluate('requests') == 0


def test_mounted_legacy_bookmarks_and_post_actions(tmp_path):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    source_fixture(tmp_path)
    app = flask.Flask(__name__)
    app.config.update(TESTING=True, SECRET_KEY='local-wcs16')
    app.register_blueprint(create_ui_blueprint(name='wcs16', experiment_project_root=str(tmp_path)),url_prefix='/ml')
    client = app.test_client()
    root = '/ml/workbench/structured'
    assert client.post(root,data={'section':'data','action':'select','path':'paths.csv','kind':'auto'}).status_code == 200
    for section in ('data','profiling'):
        response = client.get(root,query_string={'section':section})
        assert response.status_code == 200 and b'Information matrix' in response.data
    response = client.post(root,data={'section':'profiling','action':'information','measure':'mutual_information','x':'/root','y':'/root/a,b'})
    assert response.status_code == 200 and b'Scientific result' in response.data
    response = client.post(root,data={'section':'profiling','action':'structure','download':'report'})
    assert response.status_code == 200 and response.get_json()['support']['aligned_observation_rows'] == 3
    assert b'Explicit finite-categorical graphical models' in client.get(root,query_string={'section':'tools'}).data
