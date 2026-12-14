"""Recursive record navigation is presentation-only; population focus is exact."""
from pathlib import Path

from ml_lab.structured import HierarchicalDataset, StructuredObject
from ml_lab.ui.relational_source import population_view
from ml_lab.ui.structured_graph_view import make_shared_graph_payload
from test_wcs09_relational_contract import fixture, topology
from test_wcs12_hierarchy_first import HTML, _renderer, payload
from test_wcs05_collapsible_sections import page
from test_wcs15_contextual_selectors import render

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'


def test_population_navigation_describes_immediate_relationships():
    dataset = HierarchicalDataset.from_dict(fixture())
    source, meta = population_view(dataset, 'dataset.json', 'auto', population='children')
    html = render(source, meta)
    assert '(current)' in html and '(parent)' in html and '(child)' in html
    assert 'Direct child populations: grandchildren' in html
    assert 'name="focus_node"' in html
    assert 'All descendants of selected node' in html
    assert 'Same structural level' in html


def mount(page, graph, focus=''):
    html = HTML.replace('<form data-graph-population-form>', '<form data-graph-population-form><input type="hidden" name="focus_node">')
    html = html.replace('<input data-graph-row-search>', '''<select data-graph-row-hierarchy>
      <option value="">All</option><option value="roots">Roots</option>
      <option value="parents">Parents</option><option value="children">Children</option>
      <option value="ancestors">Ancestors</option><option value="descendants">Descendants</option>
      <option value="level">Level</option></select><p data-graph-hierarchy-status></p><input data-graph-row-search>''')
    page.set_content(html)
    page.evaluate('''({graph, shared, focus})=>{
      const root=document.querySelector('[data-mlwb-shared-graph]');
      root.dataset.graphModuleUrl=URL.createObjectURL(new Blob([shared],{type:'text/javascript'}));
      root.dataset.graphFocusNode=focus;
      window.fetch=async()=>({ok:true,json:async()=>graph});
      root.addEventListener('mlwb:source-open',e=>{window.actualViewer=e.detail.viewer});
      root.addEventListener('mlwb:graph-select',e=>{window.focused=e.detail});
      document.querySelector('form').addEventListener('submit',e=>{
        e.preventDefault();window.submitted=Object.fromEntries(new FormData(e.target,e.submitter));
      });
    }''', {'graph':graph,'shared':_renderer().read_text(),'focus':focus})
    page.add_script_tag(content=(UI/'static/ml_lab_structured_graph.js').read_text())
    page.wait_for_function('!!window.actualViewer')


def test_recursive_navigation_and_population_focus(page):
    dataset = HierarchicalDataset.from_dict(fixture())
    src, meta = population_view(dataset, 'dataset.json', 'auto', population='children')
    mount(page, payload(src,meta), focus='G')
    page.wait_for_function("window.focused?.id==='G'")
    filter = page.locator('[data-graph-row-hierarchy]')
    rows = page.locator('[data-graph-rows] button')
    filter.select_option('ancestors')
    assert rows.count() == 2
    assert any('(P)' in text for text in rows.all_text_contents())
    assert any('(C)' in text for text in rows.all_text_contents())
    page.evaluate("window.actualViewer.select('node','P')")
    filter.select_option('descendants')
    assert rows.count() == 3
    assert '3 structural nodes' in page.locator('[data-graph-hierarchy-status]').inner_text()
    page.locator('[data-graph-row-population]').select_option('grandchildren')
    assert rows.count() == 1 and '(G)' in rows.inner_text()
    page.locator('[data-graph-row-population]').select_option('')
    filter.select_option('children')
    assert rows.count() == 2
    page.get_by_role('button',name='Analyze parents').click()
    assert page.evaluate('window.submitted.focus_node') == 'P'
    assert page.evaluate('window.submitted.population_id') == 'parents'
    rows.filter(has_text='(C)').click()
    assert page.evaluate('window.focused.id') == 'C'
    filter.select_option('level')
    assert rows.count() == 2
    page.evaluate("window.actualViewer.select('edge','e0')")
    assert filter.input_value() == ''
    assert page.locator('[name="focus_node"]').input_value() == ''
    assert page.locator('[data-graph-surface] [data-node-id]').count() == 4


def test_dag_recursive_members_deduplicate(page):
    raw = topology('dag')
    raw['edges'].append({'id':'e3','kind':'contains','source_id':'S','target_id':'G'})
    obj = StructuredObject.from_dict(raw)
    mount(page, make_shared_graph_payload(obj,fingerprint='a'*64),focus='P')
    page.wait_for_function("window.focused?.id==='P'")
    filter=page.locator('[data-graph-row-hierarchy]')
    filter.select_option('descendants')
    rows=page.locator('[data-graph-rows] button')
    assert rows.count()==3
    rows.filter(has_text='(G)').click()
    filter.select_option('ancestors')
    assert rows.count()==3


def test_complete_descendant_scope_is_paginated_not_sampled(page):
    raw = topology()
    raw['nodes'] = [{'id': f'n{i}', 'kind':'field', 'attributes':{}} for i in range(102)]
    raw['edges'] = [{'id':f'e{i}', 'kind':'contains', 'source_id':f'n{i}', 'target_id':f'n{i+1}'} for i in range(101)]
    obj = StructuredObject.from_dict(raw)
    mount(page, make_shared_graph_payload(obj,fingerprint='a'*64),focus='n0')
    page.wait_for_function("window.focused?.id==='n0'")
    page.locator('[data-graph-row-hierarchy]').select_option('descendants')
    rows=page.locator('[data-graph-rows] button')
    assert rows.count()==80
    assert '101 structural nodes' in page.locator('[data-graph-hierarchy-status]').inner_text()
    page.locator('[data-graph-action="next-records"]').click()
    assert rows.count()==21
    rows.filter(has_text='(n101)').click()
    assert page.evaluate('window.focused.id')=='n101'
    assert rows.count()==0
    page.locator('[data-graph-row-hierarchy]').select_option('ancestors')
    assert rows.count()==80
    page.locator('[data-graph-action="next-records"]').click()
    assert rows.count()==21


def test_scope_changes_invalidate_old_members_and_sync_selected_depth(page):
    from ml_lab.ui.structured_hia_view import hierarchy_overview, inspect_workspace_scope
    obj=StructuredObject.from_dict(topology())
    graph=make_shared_graph_payload(obj,fingerprint='a'*64)
    revision=graph['view']['source_revision']
    overview=hierarchy_overview(obj,source_revision=revision)
    graph['binding_contract']={'source_digest':overview['source_digest']}
    reports={node:inspect_workspace_scope(obj,source_revision=revision,
            scope_input={'kind':'node','node_ids':[node],'level':None}) for node in ['P','G']}
    page.set_content('''<div data-mlwb-shared-graph data-hia-overview-url="overview" data-hia-inspect-url="inspect">
      <div data-graph-surface></div><section data-hia-workspace hidden>
      <output data-hia-selected-node></output><select data-hia-level></select><p data-hia-level-count></p>
      <p data-hia-status></p><pre data-hia-inspector></pre><div data-hia-members></div><p data-hia-page-info></p>
      <div data-hia-controls hidden></div>''' + ''.join(f'<button data-hia-action="{name}">{name}</button>' for name in
          ['node','branch','level','network','previous','next','export-scope','export-graph','export-svg']) + '</section></div>')
    page.evaluate('''({graph,overview,reports})=>{
      window.graph=graph;window.scopes=[];
      const root=document.querySelector('[data-mlwb-shared-graph]');
      root.addEventListener('mlwb:hia-scope',e=>window.scopes.push(e.detail.selection));
      window.fetch=async(url,options)=>{
        if(url==='overview')return {ok:true,json:async()=>overview};
        const scope=JSON.parse(options.body).scope;
        if(scope.node_ids[0]==='G')return new Promise(resolve=>window.failScope=()=>resolve({ok:false,json:async()=>({error:'stale'})}));
        return {ok:true,json:async()=>reports[scope.node_ids[0]]};
      };
      window.selectNode=(kind,id)=>root.dispatchEvent(new CustomEvent('mlwb:graph-select',{detail:{kind,id,source_revision:graph.view.source_revision}}));
      window.openSource=()=>root.dispatchEvent(new CustomEvent('mlwb:source-open',{detail:{payload:graph,viewer:{selection:null}}}));
    }''',{'graph':graph,'overview':overview,'reports':reports})
    page.add_script_tag(content=(UI/'static/ml_lab_hia_workspace.js').read_text())
    page.evaluate('window.openSource()')
    page.wait_for_function("document.querySelector('[data-hia-status]').textContent.startsWith('Hierarchy ready')")
    page.evaluate("window.selectNode('node','P')")
    page.wait_for_function('window.scopes.at(-1)?.scope.node_ids[0] === "P"')
    assert page.locator('[data-hia-action="export-scope"]').is_enabled()
    page.evaluate("window.selectNode('node','G')")
    assert page.locator('[data-hia-level]').input_value()=='2'
    assert page.evaluate('window.scopes.at(-1)') is None
    assert page.locator('[data-hia-action="export-scope"]').is_disabled()
    assert page.locator('[data-hia-members] button').count()==0
    page.evaluate('window.failScope()')
    page.wait_for_function("document.querySelector('[data-hia-status]').textContent.includes('stale')")
    assert page.locator('[data-hia-action="next"]').is_disabled()
    page.evaluate("window.selectNode('edge','e0')")
    assert page.locator('[data-hia-selected-node]').inner_text()=='None'
    assert page.locator('[data-hia-action="branch"]').is_disabled()
