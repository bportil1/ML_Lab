"""Acceptance of numeric missingness and successive duration publications."""
import csv
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import preview_owned_matrix, register_owned_matrix, resolve_matrix_source
from ml_lab.data.matrix_registration import registered_matrix_frame, read_registered_matrix
from ml_lab.data.scientific_inputs import numeric_model_columns, read_model_table
from ml_lab.experiments import ExperimentStore, select_experiment_dataset, prepare_model_handoff


def publish(path, root, ops, *, fmt='csv', order=None):
    p=preview_owned_matrix(path)
    w=preview_owned_matrix(path,dict(source=p['source'],operations=ops,page=0,page_size=2))
    q=dict(source=p['source'],working_source=w['working_source'],operations=ops,
           column_ids=order or [c['id'] for c in w['columns']],row_ids=None,format=fmt)
    return Path(register_owned_matrix(path,q,project_root=root)['path'])


def test_empty_numeric_observation_must_be_resolved_explicitly(tmp_path):
    source=tmp_path/'source.csv'
    with source.open('w',newline='') as f:
        csv.writer(f).writerows([['measurement','count'],['1.25','1'],['','2'],['3.25','3'],['4.25','4']])
    original=source.read_bytes(); p=preview_owned_matrix(source)
    assert p['source']['has_header']
    m,c=[col['id'] for col in p['columns']]
    ops=[dict(op='set_cells',edits=[dict(row_id=p['rows'][2]['id'],column_id=m,value=None)])]
    saved=publish(source,tmp_path,ops)
    frame=registered_matrix_frame(saved)
    assert frame['measurement'].tolist()==['1.25','',None,'4.25']
    assert frame.attrs['matrix_missingness']['measurement']==dict(absent=0,explicit_null=1,empty=1)
    with pytest.raises(ValueError,match='observed values that convert to missing'):
        numeric_model_columns(frame,['measurement'])
    with pytest.raises(ValueError,match='must be numeric'):
        read_model_table(saved,require_numeric_features=True)
    store=ExperimentStore(tmp_path)
    selection=select_experiment_dataset(store,saved,feature_columns=['measurement'],target_columns=['count'])
    with pytest.raises(ValueError,match='observed values that convert to missing'):
        prepare_model_handoff(store,selection['experiment_id'],'regression')
    before={p:p.read_bytes() for p in saved.parent.iterdir()}
    corrected=publish(saved,tmp_path,[dict(op='set_cells',edits=[dict(row_id=p['rows'][1]['id'],column_id=m,value='2.25')])],fmt='tsv')
    numeric=read_model_table(corrected)
    assert numeric['measurement'].iloc[:2].tolist()==[1.25,2.25]
    assert pd.isna(numeric['measurement'].iloc[2])
    assert numeric_model_columns(registered_matrix_frame(corrected),['measurement']).isna().sum().iloc[0]==1
    assert source.read_bytes()==original and all(p.read_bytes()==v for p,v in before.items())


@pytest.mark.parametrize('fmt',['csv','tsv'])
def test_microsecond_duration_survives_registration_and_reordering(tmp_path,fmt):
    source=tmp_path/'clock.csv'
    with source.open('w',newline='') as f:
        csv.writer(f).writerows([['start_time','ending_time','count'],
           *[['23:59:59.999999','00:00:00',str(i)] for i in range(10)],['','00:00:00','10']])
    p=preview_owned_matrix(source); assert p['source']['has_header']; a,b,c=[col['id'] for col in p['columns']]
    op=dict(op='derive_duration',start_column=a,end_column=b,column_id='elapsed',title='Elapsed',input_mode='time_of_day',unit='seconds',negative_policy='next_day')
    first=publish(source,tmp_path,[op],fmt=fmt,order=['elapsed',c,a,b])
    first_bytes={f:f.read_bytes() for f in first.parent.iterdir()}
    second=publish(first,tmp_path,[dict(op='rename_column',column_id='elapsed',title='Duration')],fmt='tsv' if fmt=='csv' else 'csv',order=[c,'elapsed'])
    decoded,manifest,_=read_registered_matrix(second)
    assert [r['values']['elapsed'] for r in decoded['rows']]==[1e-6]*10+[None]
    assert [r['id'] for r in decoded['rows']]==[r['id'] for r in resolve_matrix_source(source)['rows']]
    assert [c['id'] for c in decoded['columns']]==[c,'elapsed']
    assert decoded['columns'][1]['derivation']==op
    assert read_model_table(second)['Duration'].iloc[0]==1e-6
    assert pd.isna(read_model_table(second)['Duration'].iloc[-1])
    assert all(f.read_bytes()==v for f,v in first_bytes.items())
