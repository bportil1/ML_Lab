"""HDM-07: native owner bridge, source-safe complete child DataMatrix."""
from copy import deepcopy
from pathlib import Path
import json
import pytest

from ml_lab.data.hierarchical_view import browse_owned_structured_cell as browse
from ml_lab.data.hierarchical_intake import _source_id, _token
from ml_lab.data.matrix_owner import resolve_matrix_source
from pah_shared import HIERARCHICAL_SELECTION_SCHEMA

FIXTURE=Path(__file__).parent/'fixtures'/'hdm00'/'nested_cells.csv'


def extracted(tmp_path, paths=None):
    path=tmp_path/'events.csv';path.write_bytes(FIXTURE.read_bytes())
    before=path.read_bytes()
    snap=resolve_matrix_source(path,header_mode='present')
    row=next(r for r in snap['rows'] if r['values'][snap['columns'][0]['id']]=='r-events')
    binding={'source':snap['source'],'row_id':row['id'],'column_id':snap['columns'][1]['id']}
    inspected=browse(path,{'mode':'open',**binding},header_mode='present')
    hdm=inspected['hierarchical_matrix'];source=_source_id(hdm['source'])
    roots=[]
    for path_segments in (paths or [[]]):
        roots.append({'node_id':_token(source,binding['row_id'],binding['column_id'],
                segment=['node-path',path_segments]),'segments':path_segments})
    recipe={'schema':HIERARCHICAL_SELECTION_SCHEMA,'source':source,'matrix_id':hdm['matrix_id'],
            'cell':{'row_id':binding['row_id'],'column_id':binding['column_id']},
            'mode':'complete_subtree','roots':roots}
    artifact=browse(path,{'mode':'extract',**binding,'selection':recipe},header_mode='present')
    return path,before,artifact


def test_child_projection_materialization_and_nested_navigation(tmp_path):
    path,original,artifact=extracted(tmp_path)
    page=browse(path,{'mode':'child_preview','artifact':artifact,'root_index':0,
                      'offset':0,'limit':2},header_mode='present')
    tail=browse(path,{'mode':'child_preview','artifact':artifact,'root_index':0,
                      'offset':2,'limit':2},header_mode='present')
    full=browse(path,{'mode':'child_materialize','artifact':artifact,'root_index':0},header_mode='present')
    assert page['row_count']==4 and page['next_offset']==2 and tail['next_offset'] is None
    assert full['rows']==page['rows']+tail['rows']
    assert full['projection']=='array_records' and len(full['columns'])==6
    assert full['scope']=='temporary_complete' and not full['registered']
    col=next(c for c in full['columns'] if c['key']=='attribute6')
    row=full['rows'][2]
    binding={'source':full['source'],'row_id':row['id'],'column_id':col['id']}
    target={'mode':'child_browse','artifact':artifact,'root_index':0,
            'row_segment':row['segment'],'column_key':col['key']}
    opened=browse(path,{**target,'browse':{'mode':'open',**binding}},header_mode='present')
    assert opened['json_kind']=='array' and opened['original_text']=='["TEST Failed."]'
    assert opened['extraction_provenance']['original_segments']==[{'index':2},{'key':'attribute6'}]
    node=opened['hierarchical_matrix']['nodes'][0]
    children=browse(path,{**target,'browse':{'mode':'children',**binding,'node_id':node['id'],
               'segments':[],'offset':0,'limit':2}},header_mode='present')
    assert len(children['items'])==1 and children['items'][0]['node']['label']=='[0]'
    assert path.read_bytes()==original
    # Detached child materialization remains usable after original changes.
    path.write_bytes(original+b'new,[],more\n')
    assert browse(path,{'mode':'child_materialize','artifact':artifact,'root_index':0},
                  header_mode='present')==full


def test_materialization_refuses_foreign_or_absent_cell(tmp_path):
    path,_,artifact=extracted(tmp_path)
    full=browse(path,{'mode':'child_materialize','artifact':artifact,'root_index':0},header_mode='present')
    row=full['rows'][0];column=full['columns'][0]
    args={'mode':'child_browse','artifact':artifact,'root_index':0,
          'row_segment':row['segment'],'column_key':column['key'],
          'browse':{'mode':'open','source':full['source'],'row_id':row['id'],
                    'column_id':column['id']}}
    for variant in [{'browse':{**args['browse'],'source':artifact['source']}},
                    {'browse':{**args['browse'],'row_id':'forged'}},
                    {'column_key':'forged'},
                    {'row_segment':{'index':999}}]:
        with pytest.raises(ValueError):browse(path,{**args,**variant},header_mode='present')
    cols={c['key']:c for c in full['columns']}
    # Fixture rows all have six attributes, so test a synthetic absent column
    # separately in the PAH_Shared contract tests.
    assert 'attribute6' in cols
    bad=deepcopy(artifact);bad['roots'][0]['json_text']='[]'
    with pytest.raises(ValueError):
        browse(path,{'mode':'child_materialize','artifact':bad,'root_index':0},header_mode='present')
    with pytest.raises(ValueError):
        browse(path,{'mode':'child_preview','artifact':artifact,'root_index':1},header_mode='present')


def test_single_record_extraction_to_one_row_child_matrix(tmp_path):
    path,_,artifact=extracted(tmp_path,paths=[[{'index':2}]])
    matrix=browse(path,{'mode':'child_materialize','artifact':artifact,'root_index':0},header_mode='present')
    assert matrix['projection']=='single_record' and len(matrix['rows'])==1
    assert len(matrix['columns'])==6
    assert matrix['rows'][0]['original_segments']==[{'index':2}]
    assert matrix['provenance']['original_root_segments']==[{'index':2}]
