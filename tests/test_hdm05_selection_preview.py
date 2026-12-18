"""HDM-05: actual source-pinned, read-only subtree coverage and identity preview."""
from pathlib import Path
import pytest

from ml_lab.data.hierarchical_view import browse_owned_structured_cell as browse
from ml_lab.data.hierarchical_intake import _token,_source_id
from ml_lab.data.matrix_owner import MatrixSourceChanged,MatrixSourceError,resolve_matrix_source
from pah_shared import HIERARCHICAL_SELECTION_SCHEMA,HierarchicalMatrixContractError

FIXTURE=Path(__file__).parent/'fixtures'/'hdm00'/'nested_cells.csv'

def setup(tmp_path, name='r-events'):
    path=tmp_path/'events.csv';path.write_bytes(FIXTURE.read_bytes());before=path.read_bytes()
    snapshot=resolve_matrix_source(path,header_mode='present')
    row=next(r for r in snapshot['rows'] if r['values'][snapshot['columns'][0]['id']]==name)
    selector={'source':snapshot['source'],'row_id':row['id'],'column_id':snapshot['columns'][1]['id']}
    opened=browse(path,{'mode':'open',**selector},header_mode='present')
    return path,before,snapshot,selector,opened

def selection(opened,*paths):
    hdm=opened['hierarchical_matrix'];source=dict(hdm['source']);row=opened['row_id'];col=opened['column_id']
    roots=[]
    for segments in paths:
        roots.append({'node_id':_token(source,row,col,segment=['node-path',list(segments)]),
                      'segments':list(segments)})
    return {'schema':HIERARCHICAL_SELECTION_SCHEMA,'source':source,'matrix_id':hdm['matrix_id'],
            'cell':{'row_id':row,'column_id':col},'mode':'complete_subtree','roots':roots}

def preview(path,selector,recipe,**extra):
    return browse(path,{'mode':'selection_preview',**selector,'selection':recipe,**extra},header_mode='present')


def test_four_events_root_and_one_record_and_multiple_disjoint_roots(tmp_path):
    path,before,snapshot,selector,opened=setup(tmp_path)
    full=preview(path,selector,selection(opened,[]),sample_limit=10)
    assert full['schema']=='pah-shared.hierarchical-selection-preview@1'
    assert full['scope']=='whole_cell_read_only'
    assert full['totals']['source_nodes']==33
    assert full['totals']['included_nodes']==33
    assert full['totals']['included_record_nodes']==4
    assert full['totals']['excluded_nodes']==0
    assert full['samples']['excluded']['items']==[]
    assert full['samples']['included']['next_offset']==10
    first=preview(path,selector,selection(opened,[{'index':2}]),sample_limit=4)
    assert first['totals']['included_nodes']==8 and first['totals']['excluded_nodes']==25
    assert first['totals']['included_record_nodes']==1
    assert first['roots'][0]['label']=='[2]' and first['roots'][0]['direct_children']==6
    assert first['samples']['included']['items'][0]['segments']==[{'index':2}]
    assert first['samples']['excluded']['items'][0]['segments']==[]
    paged=preview(path,selector,selection(opened,[{'index':2}]),sample_offset=4,sample_limit=4)
    assert paged['samples']['included']['next_offset'] is None
    assert len(paged['samples']['included']['items'])==4
    multi=preview(path,selector,selection(opened,[{'index':0}],[{'index':3}]))
    assert multi['totals']['included_nodes']==16 and multi['totals']['included_record_nodes']==2
    assert [r['segments'] for r in multi['roots']]==[[{'index':0}],[{'index':3}]]
    assert path.read_bytes()==before and resolve_matrix_source(path,header_mode='present')==snapshot


def test_explicit_null_sparse_peer_fields_and_empty_array(tmp_path):
    path=tmp_path/'data.csv'
    path.write_text('id,payload\na,"[{""x"":null},{""y"":3}]"\nb,[]\n',encoding='utf-8')
    snapshot=resolve_matrix_source(path,header_mode='present')
    for idx in (0,1):
        selector={'source':snapshot['source'],'row_id':snapshot['rows'][idx]['id'],
                  'column_id':snapshot['columns'][1]['id']}
        opened=browse(path,{'mode':'open',**selector},header_mode='present')
        result=preview(path,selector,selection(opened,[]))
        if idx==0:
            assert result['totals']['source_null_nodes']==1
            assert result['totals']['source_absent_peer_fields']==2
            assert result['totals']['included_record_nodes']==2
            child=preview(path,selector,selection(opened,[{'index':0}]))
            assert child['totals']['included_null_nodes']==1
            assert child['totals']['included_absent_peer_fields']==1
            assert child['totals']['excluded_absent_peer_fields']==1
        else:
            assert result['totals']['source_nodes']==1
            assert result['totals']['included_nodes']==1
            assert result['roots'][0]['direct_children']==0


def test_reject_foreign_node_overlap_missing_path_and_stale_revision(tmp_path):
    path,original,snap,selector,opened=setup(tmp_path)
    base=selection(opened,[{'index':2}])
    wrong=selection(opened,[{'index':2}]);wrong['roots'][0]['node_id']='different'
    with pytest.raises(MatrixSourceError,match='identity'):
        preview(path,selector,wrong)
    missing=selection(opened,[{'index':999}])
    with pytest.raises(MatrixSourceError,match='does not exist'):
        preview(path,selector,missing)
    bad=selection(opened,[],[{'index':2}])
    with pytest.raises(HierarchicalMatrixContractError,match='overlap'):
        preview(path,selector,bad)
    stale=selection(opened,[{'index':2}]);stale['source']['revision']='different'
    with pytest.raises(HierarchicalMatrixContractError,match='stale'):
        preview(path,selector,stale)
    with pytest.raises(MatrixSourceError,match='sample_limit'):
        preview(path,selector,base,sample_limit=0)
    path.write_bytes(original+b'late,[],later\n')
    with pytest.raises(MatrixSourceChanged):
        preview(path,selector,base)
