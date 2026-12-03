"""Confirmation-free Data actions and complete-catalog predictor selection."""
import json
import shutil
import subprocess

import pytest
from test_wcs01_data_navigation import _render, UI
from test_xml_collection_export import _ready
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.experiments.datasets import describe_selection
from ml_lab.experiments.store import ExperimentStore

@pytest.mark.parametrize('template,action', [('xml_collection_export','export_replace'), ('xml_collection_provenance','regenerate_explicit')])
def test_write_buttons_not_acknowledgement_checkboxes(template,action):
    html = _render(template,template)
    assert 'type="checkbox" name="confirm"' not in html
    assert 'type="checkbox" name="overwrite"' not in html
    assert f'value="{action}"' in html
    assert 'replaced' in html or 'not overwritten' in html


def test_recipe_complete_catalog_and_metadata_markers():
    catalog = {'selected_sources':['a.xml'], 'source_fingerprints':{'a.xml':'abc'}, 'record_root_options':[], 'record_root_canonical_path':'/root', 'fields':[{'field_id':f'text:/root/f{i}','relative_path':f'f{i}','kind':'text','present_in':['a.xml'],'missing_in':[],'repeated_in':[]} for i in range(501)]}
    html = _render('xml_collection_recipe','xml_collection_recipe',catalog=catalog, fields=[],selected=['a.xml'],allow_missing_fields=True)
    assert html.count('name="field" data-predictor') == 501
    assert 'data-predictor-action="all"' in html and 'data-predictor-action="clear"' in html
    preview={'path':'a.csv','column_names':['x','Comments','label'],'dtypes':['int','str','str'],'feature_columns':['x'],'rows':2,'columns':3,'sha256':'abc','dataset_id':'id'}
    html=_render('workbench_dataset_select','workbench_select_file',preview=preview,metadata_columns=['Comments'],context={'generation':0},source_path='a.csv')
    assert 'data-predictor-metadata value="Comments"' in html
    assert html.count('name="features" data-predictor') == 3


def test_xml_metadata_opt_in_and_normal_csv_names(tmp_path):
    output=tmp_path/'collection.csv'
    materialize_xml_collection(_ready(tmp_path),output,confirm=True)
    store=ExperimentStore(tmp_path)
    assert describe_selection(store,output)['feature_columns'] == ['name','tag']
    assert describe_selection(store,output,feature_columns=['name','Comments','__source_row'])['feature_columns'] == ['name','Comments','__source_row']
    normal=tmp_path/'ordinary.csv'
    normal.write_text('Comments,__source_file,__source_row\nhi,a,1\nbye,b,2\n')
    assert describe_selection(store,normal)['feature_columns'] == ['Comments','__source_file','__source_row']


def test_bulk_js_complete_catalog_and_dirty_event():
    node=shutil.which('node')
    if not node: pytest.skip('local Node unavailable')
    # Execute real delegated handler, including off-page rows, selected target,
    # disabled field and explicitly chosen metadata, without a browser server.
    harness=r'''
const assert=require('node:assert/strict'), fs=require('node:fs');
let handlers={}, dirty=0;
const fields=Array.from({length:10001},(_,i)=>({name:'features',value:`col${i}`,checked:false,disabled:false,hidden:i>49,hasAttribute:n=>n==='data-predictor-metadata'&&i>=9999,dispatchEvent:e=>{assert.equal(e.type,'input');assert.equal(e.bubbles,true);dirty++;}}));
fields[9999].checked=true; fields[3].disabled=true;
const count={textContent:''}, table={querySelectorAll:s=>s.includes('targets')?[{value:'col7'}]:fields};
const form={querySelector:()=>table},controls={closest:()=>form,querySelector:()=>count};
const button={dataset:{predictorAction:'all'},closest:()=>controls};
global.document={readyState:'complete',addEventListener:(n,f)=>handlers[n]=f,querySelectorAll:()=>[controls]};
eval(fs.readFileSync(process.argv[1],'utf8'));
handlers.click({target:{closest:()=>button}});
assert.equal(fields[9000].checked,true);assert.equal(fields[3].checked,false);assert.equal(fields[7].checked,false);
assert.equal(fields[9999].checked,true);assert.equal(fields[10000].checked,false);
assert.equal(count.textContent,'9998 selected / 10001 fields');assert.equal(dirty,1);
handlers.click({target:{closest:()=>button}});assert.equal(dirty,1);
button.dataset.predictorAction='clear';handlers.click({target:{closest:()=>button}});
assert.equal(fields.filter(f=>f.checked).length,0);assert.equal(dirty,2);assert.equal(count.textContent,'0 selected / 10001 fields');
'''
    subprocess.run([node,'-e',harness,str(UI/'static/ml_lab_predictor_selection.js')],check=True)


def test_mounted_export_replace_and_recovery_actions(tmp_path):
    flask=pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.data.xml_collection_provenance import provenance_path
    recipe=_ready(tmp_path)
    app=flask.Flask(__name__);app.config['TESTING']=True
    app.register_blueprint(create_ui_blueprint(name='wcs',experiment_project_root=tmp_path),url_prefix='/ml')
    client=app.test_client();path='/ml/data/xml/collection/export';out=tmp_path/'combined.csv'
    data={'recipe_json':json.dumps(recipe),'output':str(out)};source=(tmp_path/'a.xml').read_bytes()
    assert client.post(path,data={**data,'mode':'preview'}).status_code==200
    assert not out.exists()
    assert client.post(path,data={**data,'mode':'export'}).status_code==400
    assert client.post(path,data={**data,'mode':'export_replace'}).status_code==200
    original=out.read_bytes()
    assert client.post(path,data={**data,'mode':'export_replace'}).status_code==200
    assert out.read_bytes()==original and (tmp_path/'a.xml').read_bytes()==source
    replay='/ml/data/xml/collection/provenance';new=tmp_path/'new.csv'
    form={'action':'regenerate_explicit','provenance_path':str(provenance_path(out)),'output':str(new)}
    assert client.post(replay,data=form).status_code==200
    assert new.read_bytes()==original
    assert client.post(replay,data=form).status_code==400
    assert new.read_bytes()==original
