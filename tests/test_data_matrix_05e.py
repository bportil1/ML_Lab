"""Manual duration through the complete ML_Lab owner/exchange boundary."""
import csv

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, finalize_owned_matrix,
                         decode_working_matrix_export, MatrixSourceChanged)


def source(tmp_path, rows):
    path=tmp_path/'intervals.csv'
    with path.open('w', newline='') as handle:
        csv.writer(handle).writerows([['start_time','end_time','state'], *rows])
    return path


def derive(p, **kw):
    a,b,_=[c['id'] for c in p['columns']]
    return dict(op='derive_duration',start_column=a,end_column=b,column_id='elapsed',
                title='Elapsed',input_mode='timestamp',unit='seconds',negative_policy='missing') | kw


def replay(path, p, ops, page=0):
    return preview_owned_matrix(path,dict(source=p['source'],operations=ops,page=page,page_size=50))


def finalize(path,p,fmt='csv'):
    return finalize_owned_matrix(path,dict(source=p['source'],working_source=p['working_source'],
        operations=p['operations'],column_ids=['elapsed',p['columns'][2]['id']],row_ids=None,format=fmt))


@pytest.mark.parametrize('fmt',['csv','tsv'])
def test_complete_duration_export_and_diagnostics(tmp_path,fmt):
    valid=['2026-12-14T08:00:00Z','2026-12-14T01:01:30-07:00','active']
    path=source(tmp_path,[valid]*101+[
        ['2026-12-14T08:00:00','2026-12-14T08:00:00','zero'],
        ['2026-12-14T08:00:00','2026-12-14T07:59:00','negative'],
        ['2026-12-14T08:00:00','2026-12-14T08:01:00Z','mixed'],
        ['bad','2026-12-14T08:01:00Z','invalid'],
        ['','2026-12-14T08:01:00Z','empty'],valid])
    original=path.read_bytes();p=preview_owned_matrix(path);op=derive(p,unit='minutes')
    edit=dict(op='set_cells',edits=[dict(row_id=replay(path,p,[],page=2)['rows'][-1]['id'],column_id=op['start_column'],value=None)])
    w=replay(path,p,[edit,op]);assert len(w['rows'])==50
    assert w['profile']['coverage']['row_count']==107
    d=w['diagnostics'][-1];assert d['counts']==dict(computed=102,absent=0,null=1,invalid=2,mixed_timezone=1,negative=1,rollover=0)
    assert len(d['issues'])==5
    out=finalize(path,w,fmt);decoded=decode_working_matrix_export(out)
    assert [c['title'] for c in decoded['columns']]==['Elapsed','state']
    assert decoded['columns'][0]['statistical_type']=='duration'
    assert decoded['columns'][0]['unit']=='minutes'
    assert decoded['columns'][0]['derivation']==op
    assert [r['values']['elapsed'] for r in decoded['rows']]==[1.5]*101+[0,None,None,None,None,None]
    assert out['manifest']['provenance']['diagnostics'][-1]==d
    assert path.read_bytes()==original
    path.write_bytes(original+b'2026-12-14T08:00:00,2026-12-14T08:01:00,changed\n')
    with pytest.raises(MatrixSourceChanged):finalize(path,w,fmt)


def test_clock_negative_policy_requires_explicit_rollover(tmp_path):
    path=source(tmp_path,[['23:59:30','00:00:30','active'],['08:00:00','08:01:00','active']])
    p=preview_owned_matrix(path)
    for policy,expected in [('missing',None),('keep',-86340),('next_day',60)]:
        w=replay(path,p,[derive(p,input_mode='time_of_day',negative_policy=policy)])
        assert w['rows'][0]['values']['elapsed']==expected
        assert w['diagnostics'][0]['counts']['rollover']==int(policy=='next_day')
    with pytest.raises(ValueError,match='distinct'):
        replay(path,p,[derive(p,input_mode='time_of_day',end_column=p['columns'][0]['id'])])
    with pytest.raises(ValueError,match='Invalid negative duration policy'):
        replay(path,p,[derive(p,negative_policy='next_day')])


def test_derived_duration_and_input_edits_rejected(tmp_path):
    path=source(tmp_path,[['08:00','08:01','active'],['09:00','09:00','idle']]);p=preview_owned_matrix(path)
    op=derive(p,input_mode='time_of_day');w=replay(path,p,[op])
    for col,msg in [('elapsed','derived duration'),(op['start_column'],'before deriving')]:
        edit=dict(op='set_cells',edits=[dict(row_id=p['rows'][0]['id'],column_id=col,value=None)])
        with pytest.raises(ValueError,match=msg):replay(path,p,[op,edit])
    assert w['rows'][0]['values']['elapsed']==60


def test_manual_duration_in_actual_ml_lab_browser_bridge(tmp_path):
    import base64
    import shutil
    from importlib.resources import files
    from pathlib import Path
    playwright=pytest.importorskip('playwright.sync_api')
    executable=shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable:
        pytest.skip('Installed Chromium required; no download attempted')
    path=source(tmp_path,[['08:00:00','08:01:00','active']]*51+[['23:59:30','00:00:30','active']])
    original=path.read_bytes();p=preview_owned_matrix(path)
    assert p['source']['has_header']
    a,b,state=[c['id'] for c in p['columns']]
    static=files('pah_shared').joinpath('static')
    script=Path(__file__).resolve().parents[1]/'src/ml_lab/ui/static/ml_lab_matrix_working.js'
    code='\n'.join([static.joinpath('matrix_inspector.mjs').read_text(),
        static.joinpath('matrix_editor.mjs').read_text(),
        '\n'.join(line for line in static.joinpath('matrix_workbench.mjs').read_text().splitlines() if not line.startswith('import '))])
    module_url='data:text/javascript;base64,'+base64.b64encode(code.encode()).decode()
    exports=[]
    def dispatch(url,body):
        try:
            if url=='/final':
                result=finalize_owned_matrix(path,body);exports.append(result)
            else:
                result=preview_owned_matrix(path,body)
            return {'ok':True,'status':200,'payload':result}
        except ValueError as exc:
            return {'ok':False,'status':400,'payload':{'error':str(exc)}}
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,
                                   args=['--no-sandbox','--disable-background-networking'])
        try:
            context=browser.new_context();context.route('**/*',lambda route:route.abort())
            page=context.new_page();page.expose_function('dispatch',dispatch)
            page.set_content('<section id="matrix-working" data-workbench-url="/preview" data-finalize-url="/final"></section>')
            page.evaluate('''url=>{document.querySelector('#matrix-working').dataset.sharedWorkbenchUrl=url;
                window.fetch=async(url,options)=>{const r=await dispatch(url,options.body?JSON.parse(options.body):null);return {ok:r.ok,status:r.status,json:async()=>r.payload}};}''',module_url)
            page.add_script_tag(content=script.read_text())
            grid=page.get_by_role('table',name='Working matrix values');grid.locator('td').first.wait_for()
            page.get_by_label('Operation',exact=True).select_option('derive_duration')
            page.get_by_label('Temporal format').select_option('time_of_day')
            start=page.get_by_label('Start column',exact=True);end=page.get_by_label('End column',exact=True)
            assert start.input_value()==end.input_value()==''
            start.select_option(a);end.select_option(b)
            page.get_by_label('Duration units').select_option('minutes')
            page.get_by_label('New column title').fill('Elapsed minutes')
            page.get_by_role('button',name='Preview operation').click()
            grid.get_by_role('columnheader',name='Elapsed minutes').wait_for()
            assert grid.locator('tbody tr').first.locator('td').last.inner_text()=='1'
            page.get_by_label(f'Select start_time ({a})',exact=True).uncheck()
            page.get_by_label(f'Select end_time ({b})',exact=True).uncheck()
            page.get_by_role('button',name='Use proposed column layout').click()
            page.get_by_role('button',name='Next page').click()
            page.wait_for_function("document.querySelector('.matrix-pagination').innerText.includes('Page 2 of 2')")
            page.get_by_text('Interval diagnostics — Elapsed minutes (minutes)',exact=True).click()
            assert 'Row 52: End precedes start' in page.get_by_label('Transformation diagnostics').inner_text()
            page.get_by_role('button',name='Finalize extraction').click()
            page.get_by_role('button',name='Download CSV',exact=True).wait_for()
            decoded=decode_working_matrix_export(exports[0])
            assert [c['title'] for c in decoded['columns']]==['state','Elapsed minutes']
            assert len(decoded['rows'])==52
            assert [r['values']['duration:1'] for r in decoded['rows']]==[1]*51+[None]
            assert path.read_bytes()==original
        finally:
            browser.close()
