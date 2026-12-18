"""HDM-06: extracted subtrees reopen independently without changing source bytes."""
from copy import deepcopy
from pathlib import Path
import json
import pytest

from ml_lab.data.hierarchical_view import browse_owned_structured_cell as browse
from ml_lab.data.hierarchical_extraction import browse_detached_structured_extraction as detached
from ml_lab.data.hierarchical_intake import _source_id, _token
from ml_lab.data.matrix_owner import MatrixSourceError,MatrixSourceChanged,resolve_matrix_source
from pah_shared import HIERARCHICAL_SELECTION_SCHEMA, validate_hierarchical_extraction

FIXTURE=Path(__file__).parent/'fixtures'/'hdm00'/'nested_cells.csv'


def fixture(tmp_path):
    path=tmp_path/'events.csv';path.write_bytes(FIXTURE.read_bytes())
    snapshot=resolve_matrix_source(path,header_mode='present')
    row=next(r for r in snapshot['rows'] if r['values'][snapshot['columns'][0]['id']]=='r-events')
    binding={'source':snapshot['source'],'row_id':row['id'],'column_id':snapshot['columns'][1]['id']}
    inspected=browse(path,{'mode':'open',**binding},header_mode='present')
    return path,snapshot,binding,inspected


def choose(inspected,*paths):
    hdm=inspected['hierarchical_matrix'];source=_source_id(hdm['source'])
    return {'schema':HIERARCHICAL_SELECTION_SCHEMA,'source':source,'matrix_id':hdm['matrix_id'],
            'cell':{'row_id':inspected['row_id'],'column_id':inspected['column_id']},
            'mode':'complete_subtree','roots':[{'node_id':_token(source,inspected['row_id'],inspected['column_id'],
                       segment=['node-path',list(path)]),'segments':list(path)} for path in paths]}


def reopen(artifact,index=0):
    binding={'root_index':index,'source':artifact['derived_source'],
             'row_id':f'extracted-root-{index}','column_id':'value'}
    opened=detached(artifact,{'mode':'open',**binding})
    return binding,opened


def test_four_event_array_extract_reopens_and_preserves_source(tmp_path):
    path,snapshot,binding,inspected=fixture(tmp_path)
    original=path.read_bytes()
    artifact=browse(path,{'mode':'extract',**binding,'selection':choose(inspected,[])},header_mode='present')
    validate_hierarchical_extraction(artifact)
    assert artifact['roots'][0]['json_text']==inspected['original_text']
    assert len(json.loads(artifact['roots'][0]['json_text']))==4
    extracted_binding,opened=reopen(artifact)
    assert opened['hierarchical_matrix']['nodes'][0]['kind']=='array'
    root=opened['hierarchical_matrix']['nodes'][0]
    result=detached(artifact,{'mode':'children',**extracted_binding,'node_id':root['id'],
                             'segments':[],'offset':0,'limit':3})
    assert [x['node']['label'] for x in result['items']]==['[0]','[1]','[2]']
    assert result['next_offset']==3
    tail=detached(artifact,{'mode':'children',**extracted_binding,'node_id':root['id'],
                             'segments':[],'offset':3,'limit':3})
    assert len(tail['items'])==1 and tail['next_offset'] is None
    child=tail['items'][0]['node']
    nested=detached(artifact,{'mode':'children',**extracted_binding,'node_id':child['id'],
                              'segments':[{'index':3}],'offset':0,'limit':10})
    assert [x['node']['label'] for x in nested['items']]==[f'attribute{i}' for i in range(1,7)]
    assert nested['items'][-1]['node']['kind']=='array'
    descendants=detached(artifact,{'mode':'raw',**extracted_binding,
         'node_id':_token(artifact['derived_source'],extracted_binding['row_id'],'value',
                          segment=['node-path',[{'index':3},{'key':'attribute6'}]]),
         'segments':[{'index':3},{'key':'attribute6'}]})
    assert json.loads(descendants['text'])==['TEST passed.']
    assert path.read_bytes()==original
    assert resolve_matrix_source(path,header_mode='present')==snapshot


def test_eop2_reroots_with_provenance_and_reopens_after_source_update(tmp_path):
    path,snapshot,binding,inspected=fixture(tmp_path)
    recipe=choose(inspected,[{'index':2}])
    artifact=browse(path,{'mode':'extract',**binding,'selection':recipe},header_mode='present')
    assert artifact['roots'][0]['source_node_id']==recipe['roots'][0]['node_id']
    assert artifact['roots'][0]['source_segments']==[{'index':2}]
    extracted_binding,opened=reopen(artifact)
    assert opened['extraction_provenance']['source_node_id']==recipe['roots'][0]['node_id']
    assert opened['hierarchical_matrix']['nodes'][0]['parent_id'] is None
    assert json.loads(artifact['roots'][0]['json_text'])['attribute3']=='eop2'
    assert json.loads(artifact['roots'][0]['json_text'])['attribute6']==['TEST Failed.']
    path.write_bytes(path.read_bytes()+b'new,[],more\n')
    with pytest.raises(MatrixSourceChanged):
        browse(path,{'mode':'extract',**binding,'selection':recipe},header_mode='present')
    assert reopen(artifact)[1]['hierarchical_matrix']['nodes'][0]['kind']=='object'
    with pytest.raises(MatrixSourceError,match='source identity'):
        detached(artifact,{'mode':'open',**{**extracted_binding,'source':snapshot['source']}})


def test_multi_root_order_and_invalid_selection_rejected(tmp_path):
    path,_,binding,inspected=fixture(tmp_path)
    recipe=choose(inspected,[{'index':3}],[{'index':0}])
    artifact=browse(path,{'mode':'extract',**binding,'selection':recipe},header_mode='present')
    assert [json.loads(r['json_text'])['attribute3'] for r in artifact['roots']]==['eop3','eop0']
    assert reopen(artifact,1)[1]['hierarchical_matrix']['nodes'][0]['label']=='[0]'
    for invalid in ('wrong-id','wrong-index'):
        bad=deepcopy(recipe)
        if invalid=='wrong-id':bad['roots'][0]['node_id']='forged'
        else:bad['roots'][0]['segments']=[{'index':99}]
        with pytest.raises(MatrixSourceError):
            browse(path,{'mode':'extract',**binding,'selection':bad},header_mode='present')
    bad=deepcopy(artifact);bad['roots'][0]['json_text']='{}'
    with pytest.raises(ValueError,match='hash mismatch'):
        reopen(bad)
    with pytest.raises(MatrixSourceError,match='root_index'):
        detached(artifact,{'mode':'open','root_index':99,'source':artifact['derived_source'],
                           'row_id':'extracted-root-99','column_id':'value'})


def test_empty_null_sparse_and_big_integer_values_remain_distinct(tmp_path):
    path=tmp_path/'varied.csv'
    big=10**80+123
    path.write_text('id,payload\na,"[{""present"":null},{""other"":[]}]"\nb,"{""big"":'+str(big)+'}"\n',encoding='utf-8')
    snapshot=resolve_matrix_source(path,header_mode='present')
    for row_idx,root_segments in [(0,[{'index':0}]),(1,[{'key':'big'}])]:
        binding={'source':snapshot['source'],'row_id':snapshot['rows'][row_idx]['id'],
                 'column_id':snapshot['columns'][1]['id']}
        inspected=browse(path,{'mode':'open',**binding},header_mode='present')
        artifact=browse(path,{'mode':'extract',**binding,'selection':choose(inspected,root_segments)},header_mode='present')
        text=artifact['roots'][0]['json_text']
        if row_idx==0:assert json.loads(text)=={'present':None} and 'other' not in text
        else: assert json.loads(text)==big and artifact['roots'][0]['kind']=='integer'
        assert reopen(artifact)[1]['status']=='parsed'


def test_descendant_numeric_lexemes_preserved_across_transport(tmp_path):
    path=tmp_path/'numbers.csv'
    # CSV quoted JSON payload: floats beyond binary64 precision, signed zero,
    # exponents, and integers beyond JS safe integer range must survive as text.
    import csv
    with path.open('w', newline='', encoding='utf-8') as file:
        writer=csv.writer(file)
        writer.writerow(['id','payload'])
        writer.writerow(['a','{"numbers":[-0,1.234567890123456789,2.300e-12,90071992547409999999]}'])
    snap=resolve_matrix_source(path,header_mode='present')
    binding={'source':snap['source'],'row_id':snap['rows'][0]['id'],'column_id':snap['columns'][1]['id']}
    inspected=browse(path,{'mode':'open',**binding},header_mode='present')
    artifact=browse(path,{'mode':'extract',**binding,'selection':choose(inspected,[{'key':'numbers'}])},header_mode='present')
    assert artifact['roots'][0]['json_text']=='[-0,1.234567890123456789,2.300e-12,90071992547409999999]'
    assert reopen(artifact)[1]['hierarchical_matrix']['nodes'][0]['kind']=='array'
    assert validate_hierarchical_extraction(artifact)['roots'][0]['json_text']==artifact['roots'][0]['json_text']
