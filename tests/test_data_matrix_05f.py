"""Persistent, project-local universal matrix publication and registration."""
import csv
import json
from pathlib import Path

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, resolve_matrix_source, resolve_selected_matrix,
                         register_owned_matrix, read_dataset_frame, read_table_page, inspect_file,
                         trace_lineage, load_provenance_event, MatrixSourceChanged, MatrixSourceError)
from ml_lab.data.matrix_registration import matrix_manifest_path, read_registered_matrix
from ml_lab.experiments import (ExperimentStore, describe_selection, verify_selection,
                                create_workbench_instance, select_workbench_dataset, get_workbench_instance)
from ml_lab.experiments.datasets import DatasetSelectionError
from ml_lab.experiments.workbench import WorkbenchConflict


def fixture(root):
    path = root / 'input.csv'
    with path.open('w', newline='') as f:
        csv.writer(f).writerows([['measurement','state','identifier','start_time','end_time'],
            *[[f'{i}.25', r'\N' if i == 0 else ('NA' if i == 1 else ''), f'{i:05d}',
               '08:00:00','08:01:00'] for i in range(101)]])
    return path


def request(path, fmt='csv'):
    p = preview_owned_matrix(path)
    a,b,c,d,e = [col['id'] for col in p['columns']]
    operations = [dict(op='set_cells', edits=[dict(row_id=p['rows'][1]['id'], column_id=a, value=None)]),
                  dict(op='derive_duration', start_column=d, end_column=e, column_id='elapsed', title='Duration',
                       input_mode='time_of_day', unit='seconds', negative_policy='missing')]
    w = preview_owned_matrix(path, dict(source=p['source'], operations=operations, page=0, page_size=50))
    return dict(source=p['source'], working_source=w['working_source'], operations=w['operations'],
                column_ids=['elapsed', c,b,a], row_ids=None, format=fmt)


@pytest.mark.parametrize('fmt',['csv','tsv'])
def test_registered_roundtrip_and_actual_sqlite_activation(tmp_path,fmt):
    path = fixture(tmp_path); original=path.read_bytes(); q=request(path,fmt)
    result=register_owned_matrix(path,q,project_root=tmp_path); derived=Path(result['path'])
    assert derived.is_relative_to(tmp_path/'analysis/data/derived')
    assert sorted(p.name for p in derived.parent.iterdir()) == sorted([derived.name, derived.name+'.matrix.json', derived.name+'.provenance.json'])
    assert path.read_bytes()==original
    assert result['columns']==['Duration','identifier','state','measurement'] and result['rows']==101
    decoded, manifest, digest=read_registered_matrix(derived)
    snap=resolve_matrix_source(derived)
    assert [c['id'] for c in snap['columns']]==q['column_ids']
    assert [r['id'] for r in snap['rows']]==[r['id'] for r in resolve_matrix_source(path)['rows']]
    assert snap['rows']==decoded['rows'] and snap['columns']==decoded['columns']
    assert snap['columns'][0]['unit']=='seconds' and snap['columns'][0]['statistical_type']=='duration'
    assert manifest['provenance']['plan']['operations']==q['operations']
    frame=read_dataset_frame(derived)
    assert frame.iloc[0].tolist()==[60,'00000',r'\N','0.25']
    assert frame.iloc[1].tolist()==[60,'00001','NA',None]
    assert frame.iloc[2].tolist()==[60,'00002','','2.25']
    assert frame.iloc[-1].tolist()==[60,'00100','','100.25']
    assert read_table_page(derived, page_size=2)['rows']==[['60.0','00000',r'\N','0.25'],['60.0','00001','NA',None]] or read_table_page(derived, page_size=2)['rows']==[['60','00000',r'\N','0.25'],['60','00001','NA',None]]
    assert inspect_file(derived).has_header and inspect_file(derived).row_count==101
    event=load_provenance_event(derived)
    assert event['derived']['path']==str(derived) and event['manifest_path']==str(matrix_manifest_path(derived))
    assert event['recipe']['snapshot']['matrix_manifest_sha256']==digest
    assert trace_lineage(derived)['chain_valid']
    store=ExperimentStore(tmp_path)
    context=create_workbench_instance(store)
    activated=select_workbench_dataset(store,context['instance_id'],derived,expected_generation=context['generation'])
    current=get_workbench_instance(ExperimentStore(tmp_path),context['instance_id'])
    assert current['status']=='ready' and current['generation']==activated['generation']
    selection=current['active_dataset']
    assert selection['matrix_manifest']['sha256']==digest
    assert verify_selection(store,selection)==selection
    assert resolve_selected_matrix(store,selection)['rows']==snap['rows']
    with pytest.raises(WorkbenchConflict):
        select_workbench_dataset(store,context['instance_id'],path,expected_generation=context['generation'])
    # A second publication never overwrites the first, even with the same recipe.
    other=register_owned_matrix(path,q,project_root=tmp_path)
    assert other['path']!=result['path'] and Path(result['path']).exists()
    assert path.read_bytes()==original


@pytest.mark.parametrize('mode',['manifest_changed','manifest_removed','table_changed'])
def test_tamper_or_missing_manifest_fails_closed(tmp_path,mode):
    path=fixture(tmp_path); result=register_owned_matrix(path,request(path),project_root=tmp_path)
    derived=Path(result['path']); selection=describe_selection(ExperimentStore(tmp_path),derived)
    manifest=matrix_manifest_path(derived)
    if mode=='manifest_changed':
        payload=json.loads(manifest.read_text()); payload['row_ids'][0]='forged'; manifest.write_text(json.dumps(payload))
    elif mode=='manifest_removed': manifest.unlink()
    else: derived.write_bytes(derived.read_bytes()+b'bad\n')
    assert inspect_file(derived).parse_status=='failed'
    with pytest.raises(ValueError): read_dataset_frame(derived)
    with pytest.raises(DatasetSelectionError): verify_selection(ExperimentStore(tmp_path),selection)
    with pytest.raises(MatrixSourceChanged): resolve_matrix_source(derived)


def test_failed_publication_cleans_only_its_staging_directory(tmp_path,monkeypatch):
    import ml_lab.data.provenance as provenance
    path=fixture(tmp_path); q=request(path); original=path.read_bytes()
    first=register_owned_matrix(path,q,project_root=tmp_path); root=Path(first['path']).parent.parent
    preserved={p:p.read_bytes() for p in Path(first['path']).parent.iterdir()}
    def fail(**kwargs): raise OSError('simulated provenance write failure')
    monkeypatch.setattr(provenance,'persist_transformation_provenance',fail)
    with pytest.raises(OSError,match='simulated'):register_owned_matrix(path,q,project_root=tmp_path)
    assert list(root.iterdir())==[Path(first['path']).parent]
    assert all(p.read_bytes()==raw for p,raw in preserved.items()) and path.read_bytes()==original


def test_output_boundary_and_stale_or_forged_request(tmp_path):
    project=tmp_path/'project'; project.mkdir(); outside=tmp_path/'outside'; outside.mkdir()
    path=fixture(project); q=request(path)
    (project/'redirect').symlink_to(outside,target_is_directory=True)
    for root in (outside, 'redirect/derived','../outside'):
        with pytest.raises(ValueError): register_owned_matrix(path,q,project_root=project,output_root=root)
    assert list(outside.iterdir())==[]
    with pytest.raises(MatrixSourceError): register_owned_matrix(path,{**q,'text':'forged'},project_root=project)
    path.write_bytes(path.read_bytes()+b'1,Active,100,08:00:00,08:01:00\n')
    with pytest.raises(MatrixSourceChanged): register_owned_matrix(path,q,project_root=project)
    assert not (project/'analysis').exists()


def test_real_http_registration_and_generation_guard(tmp_path, monkeypatch):
    pytest.importorskip('flask')
    import re
    from flask import Flask
    from ml_lab.ui import create_ui_blueprint
    import ml_lab.data as data
    path=fixture(tmp_path); q=request(path)
    app=Flask(__name__); app.config['TESTING']=True
    app.register_blueprint(create_ui_blueprint(name='matrix_test',experiment_project_root=tmp_path),url_prefix='/module')
    client=app.test_client()
    html=client.post('/module/data',data={'paths':str(path)}).get_data(as_text=True)
    source=re.search(r'href="([^"]+/data/source/[^"/]+)"',html).group(1).replace('&amp;','&')
    url=source+'/matrix/register'
    result=client.post(url,json=q); assert result.status_code==201
    payload=result.get_json(); assert payload['workbench_activated'] and payload['rows']==101
    current=client.get('/module/api/workbench/context').get_json()
    assert current['active_dataset']['path']==Path(payload['path']).relative_to(tmp_path).as_posix()
    real=data.register_owned_matrix
    def conflicting(*args,**kwargs):
        result=real(*args,**kwargs)
        store=ExperimentStore(tmp_path)
        from ml_lab.experiments.workbench import clear_workbench_dataset
        clear_workbench_dataset(store,current['instance_id'],expected_generation=current['generation'])
        return result
    monkeypatch.setattr(data,'register_owned_matrix',conflicting)
    conflict=client.post(url,json=q); assert conflict.status_code==201
    assert not conflict.get_json()['workbench_activated'] and Path(conflict.get_json()['path']).exists()
    assert client.post('/module/data/source/forged/matrix/register',json=q).status_code==404


def test_actual_workbench_save_action(tmp_path):
    import base64, shutil
    from importlib.resources import files
    playwright=pytest.importorskip('playwright.sync_api')
    executable=shutil.which('chromium') or shutil.which('chromium-browser')
    if not executable: pytest.skip('Installed Chromium required; no download attempted')
    path=fixture(tmp_path); original=path.read_bytes(); p=preview_owned_matrix(path)
    a,b,c,d,e=[col['id'] for col in p['columns']]
    static=files('pah_shared').joinpath('static')
    code='\n'.join([static.joinpath('matrix_inspector.mjs').read_text(),static.joinpath('matrix_editor.mjs').read_text(),
        '\n'.join(line for line in static.joinpath('matrix_workbench.mjs').read_text().splitlines() if not line.startswith('import '))])
    module_url='data:text/javascript;base64,'+base64.b64encode(code.encode()).decode()
    script=Path(__file__).resolve().parents[1]/'src/ml_lab/ui/static/ml_lab_matrix_working.js'; saved=[]
    def dispatch(url,body):
        try:
            if url=='/register':
                result=register_owned_matrix(path,body,project_root=tmp_path); saved.append(result)
                result={**result,'workbench_activated':False,'workbench_activation_error':'Selection changed', 'source_url':'/saved'}
            else: result=preview_owned_matrix(path,body)
            return {'ok':True,'status':200,'payload':result}
        except ValueError as exc: return {'ok':False,'status':400,'payload':{'error':str(exc)}}
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox','--disable-background-networking'])
        try:
            context=browser.new_context(); context.route('**/*',lambda route:route.abort())
            page=context.new_page(); page.expose_function('dispatch',dispatch)
            page.set_content('<section id="matrix-working" data-workbench-url="/preview" data-finalize-url="/final" data-register-url="/register"></section>')
            page.evaluate('''moduleUrl=>{document.querySelector('#matrix-working').dataset.sharedWorkbenchUrl=moduleUrl;
                window.fetch=async(url,options)=>{const r=await dispatch(url,options.body?JSON.parse(options.body):null);return {ok:r.ok,status:r.status,json:async()=>r.payload}};}''',module_url)
            page.add_script_tag(content=script.read_text())
            page.get_by_role('table',name='Working matrix values').locator('td').first.wait_for()
            for title,cid in [('start_time',d),('end_time',e),('identifier',c)]:
                page.get_by_label(f'Select {title} ({cid})',exact=True).uncheck()
            page.get_by_role('button',name='Use proposed column layout').click()
            page.get_by_role('button',name='Save as project dataset').click()
            page.get_by_role('link',name='Open saved dataset').wait_for()
            assert 'Selection changed' in page.get_by_role('status').first.inner_text()
            assert saved[0]['columns']==['measurement','state'] and saved[0]['rows']==101
            assert path.read_bytes()==original
        finally: browser.close()


def test_registered_profile_and_legacy_guard(tmp_path):
    from ml_lab.data.profiling import _load_frame, profile_file
    from ml_lab.data import commit_matrix_draft
    from ml_lab.data.transform import _read_frame
    path=fixture(tmp_path); result=register_owned_matrix(path,request(path),project_root=tmp_path)
    derived=Path(result['path']); rec=inspect_file(derived)
    frame, count, skipped=_load_frame(rec,max_rows=None,random_state=42)
    assert count==101 and skipped==0 and frame.iloc[0]['state']==r'\N'
    assert frame.iloc[1]['state']=='NA' and frame.iloc[2]['state']==''
    assert frame['measurement'].isna().sum()==1
    profile=profile_file(derived)
    assert profile.profiled_row_count==101
    assert len(_load_frame(rec,max_rows=10,random_state=42)[0])==10
    with pytest.raises(ValueError,match='universal matrix'):
        commit_matrix_draft(derived,output_root=tmp_path/'legacy',expected_sha256=rec.sha256,
                            edits=[{'row':1,'column':0,'value':'2'}])
    with pytest.raises(ValueError,match='universal matrix'):
        _read_frame(derived)


def test_xml_metadata_columns_preserved_after_rename(tmp_path):
    from test_ml_uw_21_null_aware_export import _recipe
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    from ml_lab.experiments.datasets import automatic_predictor_metadata
    path=tmp_path/'collection.csv'
    materialize_xml_collection(_recipe(tmp_path),path,confirm=True)
    p=preview_owned_matrix(path)
    names={c['title']:c['id'] for c in p['columns']}
    ops=[dict(op='rename_column',column_id=names['__source_file'],title='Origin')]
    w=preview_owned_matrix(path,dict(source=p['source'],operations=ops,page=0,page_size=50))
    q=dict(source=p['source'],working_source=w['working_source'],operations=w['operations'],
           column_ids=[c['id'] for c in w['columns']],row_ids=None,format='csv')
    result=register_owned_matrix(path,q,project_root=tmp_path)
    assert 'Origin' in automatic_predictor_metadata(result['path'])
    assert '__source_file' not in automatic_predictor_metadata(result['path'])
    assert 'Comments' in automatic_predictor_metadata(result['path'])
    selection=describe_selection(ExperimentStore(tmp_path),result['path'])
    assert 'Origin' not in selection['feature_columns'] and 'Comments' not in selection['feature_columns']
    assert resolve_matrix_source(result['path'])['rows']==resolve_matrix_source(path)['rows']
