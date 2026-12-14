"""Owner integration for explicit statistical declarations on lossless text."""
from pathlib import Path
import pytest
pytest.importorskip('pah_shared')
from ml_lab.data import preview_owned_matrix, register_owned_matrix, profile_file
from ml_lab.data.matrix_registration import read_registered_matrix, registered_matrix_frame
from ml_lab.data.scientific_inputs import numeric_model_columns, read_model_table


def test_declared_numeric_text_roundtrip_and_scientific_reuse(tmp_path):
    source=tmp_path/'source.csv'
    source.write_text('measurement,code,count\n1.250,0001,1\n2.500,0002,2\n3.750,0003,3\n4.000,0004,4\n')
    original=source.read_bytes()
    p=preview_owned_matrix(source)
    m,code,c=[col['id'] for col in p['columns']]
    ops=[dict(op='declare_type',column_id=m,statistical_type='continuous'),
         dict(op='declare_type',column_id=code,statistical_type='identifier'),
         dict(op='declare_type',column_id=c,statistical_type='count')]
    w=preview_owned_matrix(source,dict(source=p['source'],operations=ops,page=0,page_size=2))
    assert [col['statistical_type'] for col in w['profile']['columns']]==['continuous','identifier','count']
    assert all(col['kind']=='text' for col in w['columns'])
    req=dict(source=p['source'],working_source=w['working_source'],operations=ops,column_ids=[c,m,code],row_ids=None,format='tsv')
    path=Path(register_owned_matrix(source,req,project_root=tmp_path)['path'])
    decoded,_,_=read_registered_matrix(path)
    assert [col['id'] for col in decoded['columns']]==[c,m,code]
    assert [row['values'][m] for row in decoded['rows']]==['1.250','2.500','3.750','4.000']
    assert [row['values'][code] for row in decoded['rows']]==['0001','0002','0003','0004']
    reopened=preview_owned_matrix(path)
    assert [col['statistical_type'] for col in reopened['columns']]==['count','continuous','identifier']
    profile={col.name:col for col in profile_file(path).columns}
    assert profile['measurement'].detail_summary['declared_statistical_type']=='continuous'
    assert profile['count'].detail_summary['declared_statistical_type']=='count'
    frame=registered_matrix_frame(path)
    assert numeric_model_columns(frame,['measurement','count']).iloc[0].tolist()==[1.25,1]
    with pytest.raises(ValueError,match='declared identifier'):
        numeric_model_columns(frame,['code'])
    assert read_model_table(path,preserve_columns=['code'])['code'].tolist()==['0001','0002','0003','0004']
    assert source.read_bytes()==original


def test_declaration_does_not_hide_incompatible_observed_values(tmp_path):
    source=tmp_path/'source.csv';source.write_text('measurement,count\n1.25,1\n2.50,2\n3.75,3\n4.00,4\n')
    p=preview_owned_matrix(source);m=p['columns'][0]['id']
    ops=[dict(op='declare_type',column_id=m,statistical_type='continuous'),
         dict(op='set_cells',edits=[dict(row_id=p['rows'][1]['id'],column_id=m,value='')])]
    w=preview_owned_matrix(source,dict(source=p['source'],operations=ops,page=0,page_size=2))
    req=dict(source=p['source'],working_source=w['working_source'],operations=ops,column_ids=[c['id'] for c in w['columns']],row_ids=None,format='csv')
    path=Path(register_owned_matrix(source,req,project_root=tmp_path)['path'])
    frame=registered_matrix_frame(path)
    assert frame['measurement'].iloc[1]==''
    with pytest.raises(ValueError,match='observed values that convert to missing'):
        read_model_table(path)
