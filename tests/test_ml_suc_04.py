"""Matrix-first presentation: source and association graphs are opt-in.

Browser fixtures use the actual Jinja markup and local Shared renderer, with
owner-generated responses substituted for HTTP. No remote resources are used.
"""
from pathlib import Path
from test_wcs07_shared_matrix import install_readonly_matrix
import json

from ml_lab.structured import HierarchicalDataset
from ml_lab.structured.network_information import analyze_observed_network
from ml_lab.ui.relational_source import population_view
from ml_lab.ui.structured_network_view import association_view
from ml_lab.ui.structured_workbench import read_source
from test_wcs09_relational_contract import fixture
from test_wcs12_hierarchy_first import _renderer, payload
from test_wcs15_contextual_selectors import render, source_fixture
from test_wcs05_collapsible_sections import page

STATIC = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static'


def test_population_controls_and_linked_analysis_do_not_require_graph():
    dataset = HierarchicalDataset.from_dict(fixture())
    source, meta = population_view(dataset, 'dataset.json', 'auto', population='children')
    for shared in (True, False):
        html = render(source, meta, shared_graph_available=shared)
        assert 'data-mlwb-fold="suc04.populations"' in html
        assert 'data-mlwb-fold="suc04.populations" data-mlwb-folded' not in html
        assert html.index('data-graph-population-form') < html.index('data-mlwb-information-network')
        assert html.count('data-cross-population') == 1
        assert html.index('data-mlwb-information-network') < html.index('data-cross-population') < html.index('id="mlwb-source-structure"')
        assert 'Population: children' in html
        assert 'data-graph-auto-open' not in html
        assert '<details data-network-association-view>' in html


def test_topology_only_has_disabled_matrix_and_accessible_source(tmp_path, page):
    (tmp_path / 'source.json').write_text(json.dumps({'root': {'nested': {'x': 1}}}))
    source, meta = read_source(tmp_path, 'source.json', 'json')
    page.set_content(render(source, meta))
    assert page.locator('[data-network-action="compute"]').is_disabled()
    assert 'no aligned observed variables' in page.locator('[data-network-status]').inner_text()
    assert page.locator('[data-graph-action="open"]').is_enabled()
    assert page.locator('[data-graph-surface]').is_hidden()


def test_matrix_first_then_explicit_source_graph_preserves_result(tmp_path, page):
    page.set_default_timeout(8000)
    source, meta = source_fixture(tmp_path)
    revision = 'sha256:' + meta['sha256']
    report = analyze_observed_network(source, min_samples=2)
    result = {'source_revision': revision, 'report': report,
              'view': association_view(report, source_revision=revision)}
    page.set_content(render(source, meta))
    page.add_style_tag(content=(STATIC/'ml_lab_workbench.css').read_text())
    page.evaluate('''({result, graph, shared})=>{
      const source=document.querySelector('[data-mlwb-shared-graph]');
      const matrix=document.querySelector('[data-mlwb-information-network]');
      const moduleUrl=URL.createObjectURL(new Blob([
        'globalThis.graphImports=(globalThis.graphImports||0)+1;\\n',shared],{type:'text/javascript'}));
      source.dataset.graphModuleUrl=moduleUrl;
      matrix.dataset.sharedGraphUrl=moduleUrl;
      window.calls=[];
      window.fetch=async(url,opts)=>{
        window.calls.push({url,method:opts.method});
        if(url===source.dataset.graphPayloadUrl)return {ok:true,json:async()=>graph};
        if(url===matrix.dataset.networkUrl)return {ok:true,json:async()=>result};
        throw Error('Unexpected fixture request: '+url);
      };
    }''', {'result':result,'graph':payload(source,meta),'shared':_renderer().read_text()})
    install_readonly_matrix(page)
    for script in ('ml_lab_structured_graph.js','ml_lab_structured_network.js'):
        page.add_script_tag(content=(STATIC/script).read_text())
    assert page.evaluate('calls') == []
    assert page.evaluate('window.graphImports||0') == 0
    assert page.locator('[data-graph-surface]').is_hidden()
    assert page.locator('[data-network-results]').is_hidden()
    page.locator('[data-network-min-samples]').fill('2')
    page.locator('[data-network-action="compute"]').click()
    page.wait_for_function('document.querySelectorAll("[data-network-matrix] td").length===25')
    assert page.evaluate('calls.map(c=>c.method)') == ['POST']
    assert page.evaluate('window.graphImports||0') == 0
    assert page.locator('[data-graph-surface]').is_hidden()
    cell = page.locator('[data-network-matrix] td button').nth(1)
    cell.click()
    evidence = page.locator('[data-network-inspector]').inner_text()
    assert json.loads(evidence)['record_type']=='empirical_association'
    page.locator('[data-graph-action="open"]').click()
    page.wait_for_function('document.querySelectorAll("[data-graph-rows] button").length>0')
    assert page.evaluate('calls.map(c=>c.method)') == ['POST','GET']
    assert page.evaluate('window.graphImports') == 1
    assert page.locator('[data-graph-surface]').is_visible()
    assert page.locator('[data-network-matrix] td').count() == 25
    page.locator('[data-graph-action="close"]').click()
    assert page.locator('[data-graph-surface]').is_hidden()
    assert page.locator('[data-network-inspector]').inner_text() == evidence
    assert page.locator('[data-network-action="export"]').is_enabled()
    assert page.evaluate('calls.map(c=>c.method)') == ['POST','GET']


def test_linked_population_analysis_without_renderer(page):
    from test_wcs14_cross_population import dataset_raw, run
    dataset = HierarchicalDataset.from_dict(dataset_raw())
    source, meta = population_view(dataset, 'related.json', 'auto')
    report = run(mode='occurrence', left=[], right=[])
    page.set_content(render(source, meta, shared_graph_available=False))
    page.evaluate('''report=>{
      window.calls=[];
      window.fetch=async(url,opts)=>{
        const config=JSON.parse(opts.body);window.calls.push(config);
        return {ok:true,json:async()=>({source_revision:config.source_revision,configuration:config,report})};
      };
    }''', report)
    page.add_script_tag(content=(STATIC/'ml_lab_hia_cross_population.js').read_text())
    assert page.locator('[data-mlwb-shared-graph]').count() == 0
    assert page.locator('[data-network-action="compute"]').is_enabled()
    assert page.locator('[data-cross-compute]').is_enabled()
    assert page.evaluate('calls') == []
    page.locator('[data-cross-ancestor]').select_option('parents')
    page.locator('[data-cross-descendant]').select_option('children')
    page.locator('[data-cross-compute]').click()
    page.wait_for_function('!document.querySelector("[data-cross-results]").hidden')
    result = json.loads(page.locator('[data-cross-report]').text_content())
    assert result['report']['count_distribution'] == report['count_distribution']
    assert page.locator('[data-cross-export]').is_enabled()
    assert page.evaluate('calls.length') == 1
    assert page.locator('[data-network-results]').is_hidden()
