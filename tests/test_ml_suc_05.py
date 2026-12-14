"""Shared read-only matrix and optional graph share exact evidence identities."""
import json
from pathlib import Path
from test_wcs05_collapsible_sections import page
from test_wcs07_shared_matrix import install_readonly_matrix
from test_wcs15_contextual_selectors import source_fixture, render
from test_wcs12_hierarchy_first import _renderer
from ml_lab.structured.network_information import analyze_observed_network
from ml_lab.ui.structured_network_view import association_view

STATIC = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static'


def load(page, tmp_path, *, shared_matrix=True):
    source, meta = source_fixture(tmp_path)
    revision = 'sha256:' + meta['sha256']
    report = analyze_observed_network(source, min_samples=2)
    # Keep one explicitly unavailable pair in the report, but not in the graph.
    report['pairs'][-1].update(status='insufficient_samples', value_bits=None)
    view = association_view(report, source_revision=revision)
    data = {'source_revision':revision, 'report':report,'view':view}
    page.set_content(render(source,meta))
    page.evaluate('''({data,shared})=>{
      const p=document.querySelector('[data-mlwb-information-network]');
      p.dataset.sharedGraphUrl=URL.createObjectURL(new Blob([shared],{type:'text/javascript'}));
      p.dataset.sharedMatrixUrl=URL.createObjectURL(new Blob(['throw Error("missing shared matrix")'],{type:'text/javascript'}));
      window.calls=0;window.fetch=async()=>{window.calls++;return {ok:true,json:async()=>data}};
    }''', {'data':data,'shared':_renderer().read_text()})
    if shared_matrix: install_readonly_matrix(page)
    page.add_script_tag(content=(STATIC/'ml_lab_structured_network.js').read_text())
    page.locator('[data-network-action="compute"]').click()
    page.wait_for_function('!document.querySelector("[data-network-action=compute]").disabled')
    return report,view


def test_symmetric_selection_and_filtered_graph(page,tmp_path):
    page.set_default_timeout(8000)
    report,view = load(page,tmp_path)
    assert page.locator('[data-network-matrix] td').count()==25
    cell = page.locator('[data-network-matrix] tbody tr').nth(0).locator('td').nth(1).locator('button')
    cell.click()
    pair_id = json.loads(page.locator('[data-network-inspector]').inner_text())['id']
    assert page.locator('[data-network-matrix] [aria-current=true]').count()==2
    assert page.locator('[data-network-matrix] tbody tr').nth(1).locator('td').nth(0).locator('button').get_attribute('aria-current')=='true'
    page.locator('[data-network-threshold]').evaluate('(e)=>e.value="0"')
    page.locator('[data-network-association-view] summary').click()
    page.wait_for_function('!!document.querySelector("[data-network-surface] .pah-ig-edge.is-selected")')
    assert page.locator('[data-network-surface] .pah-ig-edge.is-selected').get_attribute('data-edge-id')==pair_id
    node = page.locator('[data-network-surface] [data-node-id]').first
    node_id = node.get_attribute('data-node-id')
    node.evaluate("e=>e.dispatchEvent(new MouseEvent('click',{bubbles:true}))")
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['id']==node_id
    assert page.locator('[data-network-matrix] [aria-current=true]').count()==1
    edge = page.locator('[data-network-surface] [data-edge-id]').first
    graph_pair = edge.get_attribute('data-edge-id')
    edge.evaluate("e=>e.dispatchEvent(new MouseEvent('click',{bubbles:true}))")
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['id']==graph_pair
    assert page.locator('[data-network-matrix] [aria-current=true]').count()==2
    cell.click()
    page.locator('[data-network-threshold]').fill('1000')
    page.locator('[data-network-threshold]').dispatch_event('change')
    assert page.locator('[data-network-surface] .pah-ig-edge.is-selected').count()==0
    assert page.locator('[data-network-matrix] [aria-current=true]').count()==2
    assert 'current graph threshold' in page.locator('[data-network-selection-status]').inner_text()
    page.locator('[data-network-threshold]').fill('0')
    page.locator('[data-network-threshold]').dispatch_event('change')
    assert page.locator('[data-network-surface] .pah-ig-edge.is-selected').get_attribute('data-edge-id')==pair_id
    missing = report['pairs'][-1]
    axes = [n['id'] for n in report['nodes']]
    r,c = axes.index(missing['source_id']),axes.index(missing['target_id'])
    page.locator('[data-network-matrix] tbody tr').nth(r).locator('td').nth(c).locator('button').click()
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['id']==missing['id']
    assert page.locator('[data-network-surface] .is-selected').count()==0
    assert 'no measured graph edge' in page.locator('[data-network-selection-status]').inner_text()
    page.locator('[data-network-association-view] summary').click()
    page.locator('[data-network-action=clear]').click()
    assert page.locator('[data-network-matrix] [aria-current=true]').count()==0
    assert page.locator('[data-network-matrix] td').count()==25
    assert page.evaluate('calls')==1


def test_missing_shared_matrix_retains_complete_report(page,tmp_path):
    report,_ = load(page,tmp_path,shared_matrix=False)
    assert 'Shared read-only matrix unavailable' in page.locator('[data-network-status]').inner_text()
    assert page.locator('[data-network-action=export]').is_enabled()
    page.evaluate('''()=>{const original=URL.createObjectURL.bind(URL);URL.createObjectURL=b=>{window.exported=b.text().then(JSON.parse);return original(b)};HTMLAnchorElement.prototype.click=function(){}}''')
    page.locator('[data-network-action=export]').click()
    assert page.evaluate('exported')['report']==report
    assert page.evaluate('calls')==1
