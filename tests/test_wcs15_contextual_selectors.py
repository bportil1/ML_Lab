"""WCS-15: exact identifiers, source-scoped choices and real DOM integration."""
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader

from ml_lab.structured import StructuredContractError, source_sha256
from ml_lab.ui.structured_workbench import analyze, read_source, selected_names, selection_fields, model_query_ids
from ml_lab.ui.structured_graph_view import make_shared_graph_payload
from ml_lab.ui.structured_sandbox import _names, _optional_name
from test_wcs05_collapsible_sections import page

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
STATIC = UI / 'static'
LONG = '/root/branch/' + 'long_identifier_' * 40
FIELDS = ['/root', '/root/a,b', LONG, '/root/branch/c', '/other/other']


class Form(dict):
    """Test double for MultiDict; no Flask dependency for headless tests."""
    def getlist(self, name):
        return list(self.get(name, []))


def source_fixture(tmp_path):
    path = tmp_path / 'paths.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows([['A','1','X','q','B'], ['B','2','Y','p','A'], ['A','1','X','p','B']])
    return read_source(tmp_path, path.name, 'auto')


def render(source, meta, section='data', form=None, model_text='', report=None, shared_graph_available=True):
    env = Environment(loader=FileSystemLoader(UI/'templates'), autoescape=True)
    form = form or {}
    context = {'status':'ready','generation':1,'instance_id':'fixture','experiment_revision':1,
               'active_dataset':{'path':meta['path'],'rows':meta['rows'],'columns':len(meta['variables']),'sha256':meta['sha256']}}
    html=env.get_template('ml_lab_ui/workbench_structured.html').render(
        version='test',request=SimpleNamespace(blueprint='ml',endpoint='ml.workbench_structured',args={},form={},values={}),
        url_for=lambda endpoint, **kw: '/fixture/'+endpoint.split('.')[-1], workspace_tools=[],workspace_scope='fixture',
        sections=[('data','Data'),('profiling','Feature Profiling'),('representation','Representation'),('comparison','Comparison'),('tools','General ML Tools')],
        section=section, selection=meta, source=meta, active_context=context, view_mode='active',
        selected_fields=selection_fields(form), selector_nodes=[n['id'] for n in source.nodes],
        model_query_ids=model_query_ids(model_text), model_text=model_text, values=form,
        kinds=[], discovered=[], report=report, report_json=json.dumps(report, ensure_ascii=False) if report is not None else '', chart=[],error=None,shared_graph_available=shared_graph_available,
        shared_graph_revision='abc',graph_controller_revision='abc')
    return re.sub(r'<script[^>]*src="[^"]*"[^>]*></script>|<link[^>]*rel="stylesheet"[^>]*>', '', html)


def test_exact_post_selection_preserves_order_and_commas(tmp_path):
    source,_=source_fixture(tmp_path)
    form=Form(variables__selection='1',variables=[LONG,'/root/a,b'])
    assert selected_names(form,'variables')==(LONG,'/root/a,b')
    report,_=analyze(source,'profiling','observations',form)
    assert list(report['variables'])==[LONG,'/root/a,b']
    assert selected_names(Form(given__selection='1'),'given')==()
    assert selected_names({'given':'x,y'},'given')==('x','y')
    with pytest.raises(StructuredContractError): selected_names(Form(given__selection='1',given=['x','x']),'given')
    assert model_query_ids('{"variables":null}')==[]
    assert model_query_ids('{"variables":[{"id":"a,b"},{"id":"c"}]}')==['a,b','c']
    assert len(_names([f'{LONG}/{i}' for i in range(1001)],'test'))==1001
    assert _optional_name(LONG,'test')==LONG


def test_real_templates_have_native_exact_selections(tmp_path):
    source,meta=source_fixture(tmp_path)
    for section in ('data','profiling','representation','comparison','tools'):
        html=render(source,meta,section)
        assert 'data-wcs15-variables' in html
        assert 'data-wcs15-picker' in html
        assert not re.search(r'<input[^>]+name="(?:x|y|given|roots|projection|predictors|retained|group|query|variables|numeric)"',html)
    html=render(source,meta,'profiling',Form(groups__selection='1',groups=[LONG,'/root/a,b']))
    assert 'name="groups__selection" value="1"' in html
    assert LONG in html
    # The same form keeps legacy text API support; GUI never splits IDs.
    assert 'name="given__selection" value="1"' in html


def install(page, names=('ml_lab_structured_selectors.js',)):
    page.add_style_tag(content=(STATIC/'ml_lab_hia_visuals.css').read_text())
    for name in names: page.add_script_tag(content=(STATIC/name).read_text())


def test_browser_complete_search_order_and_form_data(page):
    page.set_content('''<form><label>Groups<select multiple name="groups" data-wcs15-picker data-wcs15-ordered></select></label></form>''')
    page.evaluate('''long=>{const s=document.querySelector('select');for(let i=0;i<10001;i++)s.append(new Option('variable '+i,'id/'+i));s.append(new Option('Comma name','/a,b'),new Option('Long path',long));}''',LONG)
    install(page)
    picker=page.locator('select[name=groups]')
    assert picker.locator('option').count()==10003
    search=page.get_by_role('searchbox',name='Search Groups')
    search.fill('/a,b')
    page.get_by_role('button',name='Select matching').click()
    search.fill('Long path')
    page.get_by_role('button',name='Select matching').click()
    assert page.evaluate("Array.from(new FormData(document.querySelector('form')).getAll('groups'))")==['/a,b',LONG]
    page.get_by_role('button',name='Up',exact=True).last.click()
    assert page.evaluate("new FormData(document.querySelector('form')).getAll('groups')")==[LONG,'/a,b']
    # Search never drops a selected value.
    search.fill('nonexistent')
    assert picker.locator('option:checked').count()==2
    page.get_by_role('button',name='Clear selection').click()
    assert picker.locator('option:checked').count()==0


def test_browser_verified_scope_bulk_and_population_reset(page,tmp_path):
    page.set_default_timeout(3000)
    source,meta=source_fixture(tmp_path)
    payload=make_shared_graph_payload(source,fingerprint=meta['sha256'],metadata=meta)
    payload['binding_contract']={'source_digest':source_sha256(source),'observed_columns':meta['variables'],
       'verified_mappings':meta['verified_mappings'],'schema':'ml-lab.observation-binding-plan@1','observation_unit':source.observation_unit}
    ids={m['variable_id']:m['node_id'] for m in meta['verified_mappings']}
    page.set_content(render(source,meta))
    errors=[];page.on('pageerror',lambda exc:errors.append(str(exc)))
    install(page,('ml_lab_hia_branch.js','ml_lab_hia_level.js','ml_lab_hia_network.js','ml_lab_hia_conditional.js','ml_lab_hia_factorization.js','ml_lab_hia_neighbors.js','ml_lab_structured_sandbox.js','ml_lab_structured_selectors.js'))
    page.evaluate('''p=>{window.p=p;window.emit=(name,detail)=>document.querySelector('[data-mlwb-shared-graph]').dispatchEvent(new CustomEvent(name,{detail}));emit('mlwb:source-open',{payload:p});}''',payload)
    root=page.locator('[data-mlwb-shared-graph]')
    assert root.locator('[data-hia-network-node] option').count()==len(FIELDS)+1
    branch_id=next(n['id'] for n in source.nodes if n.get('label')=='branch')
    page.evaluate('''([branch,ids])=>emit('mlwb:hia-scope',{source_revision:p.view.source_revision,source_digest:p.binding_contract.source_digest,selection:{scope:{kind:'branch',node_ids:[branch]},node_ids:[branch,...ids]}})''',[branch_id,[ids[LONG],ids['/root/branch/c']]])
    assert root.locator('[data-hia-branch-node] option').count()==3
    assert root.locator('[data-hia-branch-context-node] option').count()==4
    root.locator('[data-hia-branch-node]').select_option(ids[LONG])
    assert root.locator('[data-hia-branch-column]').input_value()==LONG
    root.locator('[data-wcs15-add=branch]').click(force=True)
    assert root.locator('[data-hia-branch-mappings] button').count()==2
    root.locator('[data-wcs15-add=branch]').click(force=True)
    assert root.locator('[data-hia-branch-mappings] button').count()==2
    # Prior-level selectors exclude nodes at the selected depth or later.
    depth=int(next(n['group'] for n in payload['view']['nodes'] if n['id']==ids[LONG]).split('-')[1])
    page.evaluate('''([depth,ids])=>emit('mlwb:hia-scope',{source_revision:p.view.source_revision,source_digest:p.binding_contract.source_digest,selection:{scope:{kind:'level',level:depth},node_ids:ids}})''',[depth,[ids[LONG],ids['/root/branch/c']]])
    root.locator('[data-hia-conditional-role]').select_option('level')
    root.locator('[data-wcs15-add=conditional]').click(force=True)
    root.locator('[data-hia-conditional-role]').select_option('prior')
    options=root.locator('[data-hia-conditional-node] option').evaluate_all('(xs)=>xs.map(x=>x.value)')
    assert ids['/root'] in options and ids[LONG] not in options
    root.locator('[data-wcs15-add=conditional]').click(force=True)
    assert root.locator('[data-hia-conditional-mappings] button').count()>=3
    root.locator('[data-hia-factorization-options] > summary').click()
    root.locator('[data-hia-factorization-mode]').select_option('explicit_prior_parent_sets')
    assert root.locator('[data-wcs15-factor-parents] select').count()==2
    root.locator('[data-wcs15-factor-parents] label').filter(has_text='Prior parents for '+LONG).locator('select').select_option(ids['/root'])
    root.get_by_role('button',name='Use selected parent sets').click()
    assert json.loads(root.locator('[data-hia-factorization-parents]').input_value())[ids[LONG]]==[ids['/root']]
    # Explicit reset invalidates every candidate list rather than leaking a previous population.
    page.evaluate("emit('mlwb:source-reset',{})")
    assert root.locator('[data-hia-network-node] option').count()==1
    assert root.locator('[data-su10-groups] option').count()==0
    assert root.locator('[data-hia-conditional-node] option').count()==1
    assert not errors,errors


def test_browser_guided_binning_and_evidence(page,tmp_path):
    page.set_default_timeout(3000)
    source,meta=source_fixture(tmp_path)
    page.set_content(render(source,meta,'profiling'))
    install(page)
    panel=page.locator('form').filter(has=page.locator('textarea[name=bins]')).locator('.mlwb-wcs15-json-editor')
    panel.locator('select').first.select_option('/root/a,b')
    panel.locator('select').nth(1).select_option('equal_width')
    panel.locator('input[type=number]').fill('7')
    panel.get_by_role('button',name='Add / update selected variable').click()
    assert json.loads(page.locator('textarea[name=bins]').input_value())=={'/root/a,b':{'mode':'equal_width','bins':7}}, panel.locator('p').text_content()
    model=json.dumps({'variables':[{'id':'model,a','states':['','yes']},{'id':'model,b','states':['no']}]})
    page.set_content(render(source,meta,'tools',model_text=model))
    install(page)
    assert page.locator('select[name=query] option').count()==2
    panel=page.locator('form').filter(has=page.locator('[name=evidence]')).locator('.mlwb-wcs15-json-editor')
    panel.locator('select').first.select_option('model,a')
    panel.locator('select').nth(1).select_option('')
    panel.get_by_role('button',name='Add / update selected variable').click()
    assert json.loads(page.locator('[name=evidence]').input_value())=={'model,a':''}
