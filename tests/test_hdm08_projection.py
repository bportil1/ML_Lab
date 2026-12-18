"""HDM-08: offline owner authorization and typed projection round-trip."""
from copy import deepcopy
from pathlib import Path
import pytest
from ml_lab.data.hierarchical_view import browse_owned_structured_cell as browse
from ml_lab.data.hierarchical_intake import _source_id, _token
from ml_lab.data.matrix_owner import resolve_matrix_source
from pah_shared import HIERARCHICAL_SELECTION_SCHEMA, HIERARCHICAL_PROJECTION_PLAN_SCHEMA

FIXTURE=Path(__file__).parent/'fixtures'/'hdm00'/'nested_cells.csv'


def extracted(tmp_path):
    path=tmp_path/'events.csv';path.write_bytes(FIXTURE.read_bytes())
    snap=resolve_matrix_source(path,header_mode='present')
    row=next(r for r in snap['rows'] if r['values'][snap['columns'][0]['id']]=='r-events')
    cell={'source':snap['source'],'row_id':row['id'],'column_id':snap['columns'][1]['id']}
    opened=browse(path,{'mode':'open',**cell},header_mode='present')
    source=_source_id(opened['hierarchical_matrix']['source'])
    selection={'schema':HIERARCHICAL_SELECTION_SCHEMA,'source':source,
       'matrix_id':opened['hierarchical_matrix']['matrix_id'],
       'cell':{'row_id':cell['row_id'],'column_id':cell['column_id']},
       'mode':'complete_subtree',
       'roots':[{'node_id':_token(source,cell['row_id'],cell['column_id'],
                 segment=['node-path',[]]),'segments':[]}]}
    return path,browse(path,{'mode':'extract',**cell,'selection':selection},header_mode='present')


def plan(a,cols,segments=None):
    return {'schema':HIERARCHICAL_PROJECTION_PLAN_SCHEMA,'extraction_artifact_id':a['artifact_id'],
       'extraction_fingerprint':a['content_fingerprint'],
       'roots':[{'root_index':0,'row_segments':segments}], 'columns':cols}


def test_projection_and_nested_browse_preserve_source(tmp_path):
    path,a=extracted(tmp_path);original=path.read_bytes()
    p=plan(a,['attribute6','attribute3'],[{'index':3},{'index':0}])
    request={'artifact':a,'plan':p}
    window=browse(path,{'mode':'projection_preview',**request,'offset':0,'limit':1},header_mode='present')
    end=browse(path,{'mode':'projection_preview',**request,'offset':1,'limit':1},header_mode='present')
    full=browse(path,{'mode':'projection_materialize',**request},header_mode='present')
    assert window['row_count']==2 and window['next_offset']==1
    assert full['rows']==window['rows']+end['rows']
    assert [c['key'] for c in full['columns']]==['attribute6','attribute3']
    assert [r['label'] for r in full['rows']]==['3','0']
    row=full['rows'][0];column=full['columns'][0]
    target={'mode':'projection_browse',**request,'root_index':0,
       'row_segment':row['segment'],'column_key':column['key']}
    bind={'source':full['source'],'row_id':row['id'],'column_id':column['id']}
    opened=browse(path,{**target,'browse':{'mode':'open',**bind}},header_mode='present')
    assert opened['original_text']=='["TEST passed."]'
    root=opened['hierarchical_matrix']['nodes'][0]
    children=browse(path,{**target,'browse':{'mode':'children',**bind,'node_id':root['id'],
        'segments':[],'offset':0,'limit':2}},header_mode='present')
    assert children['items'][0]['node']['label']=='[0]'
    assert path.read_bytes()==original
    assert not full['registered']
    path.write_bytes(original+b'new,[],more\n')
    assert browse(path,{'mode':'projection_materialize',**request},header_mode='present')==full


def test_projection_rejects_invalid_and_tampered_requests(tmp_path):
    path,a=extracted(tmp_path)
    p=plan(a,['attribute3'])
    good=browse(path,{'mode':'projection_materialize','artifact':a,'plan':p},header_mode='present')
    row=good['rows'][0];column=good['columns'][0]
    args={'mode':'projection_browse','artifact':a,'plan':p,
       'root_index':0,'row_segment':row['segment'],'column_key':column['key'],
       'browse':{'mode':'open','source':good['source'],'row_id':row['id'],'column_id':column['id']}}
    for update in ({'row_segment':{'index':80}}, {'column_key':'bogus'},
                   {'browse':{**args['browse'],'row_id':'fake'}},
                   {'browse':{**args['browse'],'source':a['source']}}):
        with pytest.raises(ValueError):browse(path,{**args,**update},header_mode='present')
    for update in ({'columns':['attribute3','attribute3']},
                   {'extraction_artifact_id':'forged'}, {'roots':[{'root_index':0,'row_segments':[{'index':99}]}]}):
        with pytest.raises(ValueError):browse(path,{'mode':'projection_materialize',
            'artifact':a,'plan':{**p,**update}},header_mode='present')
    bad=deepcopy(a);bad['roots'][0]['json_text']='[]'
    with pytest.raises(ValueError):browse(path,{'mode':'projection_materialize',
        'artifact':bad,'plan':p},header_mode='present')
