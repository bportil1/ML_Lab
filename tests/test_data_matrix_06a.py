"""Source revision and identity acceptance for the shared matrix lifecycle."""
import csv
from pathlib import Path
from hashlib import sha256

import pytest

pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, resolve_matrix_source, resolve_selected_matrix,
                         register_owned_matrix, MatrixSourceChanged)
from ml_lab.data.matrix_registration import read_registered_matrix
from ml_lab.experiments import ExperimentStore, describe_selection
from test_data_matrix_05f import fixture, request


def _files(path):
    return {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}


def test_chained_publications_preserve_stable_ids_and_prior_bytes(tmp_path):
    path = fixture(tmp_path); original = path.read_bytes()
    q = request(path)
    first = Path(register_owned_matrix(path, q, project_root=tmp_path)['path'])
    before = _files(first)
    s = resolve_matrix_source(first)
    p = preview_owned_matrix(first)
    ids = [c['id'] for c in s['columns']]
    ops = [dict(op='rename_column', column_id=ids[-1], title='Renamed measurement')]
    w = preview_owned_matrix(first, dict(source=p['source'], operations=ops, page=1, page_size=50))
    q2 = dict(source=p['source'], working_source=w['working_source'], operations=ops,
              column_ids=ids[::-1], row_ids=None, format='tsv')
    second = Path(register_owned_matrix(first, q2, project_root=tmp_path)['path'])
    reopened = resolve_matrix_source(second)
    assert reopened['source']['artifact_id'] != s['source']['artifact_id']
    assert reopened['rows'] == s['rows']
    assert [c['id'] for c in reopened['columns']] == ids[::-1]
    assert reopened['columns'][0]['title'] == 'Renamed measurement'
    assert path.read_bytes() == original and _files(first) == before
    store = ExperimentStore(tmp_path)
    assert resolve_selected_matrix(store, describe_selection(store, second)) == reopened
    with pytest.raises(MatrixSourceChanged): resolve_matrix_source(second, expected_source=s['source'])


@pytest.mark.parametrize('change', ['rewrite', 'remove'])
def test_pinned_owner_rejects_changed_lineage(tmp_path, change):
    path = fixture(tmp_path)
    derived = Path(register_owned_matrix(path, request(path), project_root=tmp_path)['path'])
    p = preview_owned_matrix(derived)
    lineage = Path(str(derived) + '.provenance.json')
    assert p['source']['provenance_sha256'] == sha256(lineage.read_bytes()).hexdigest()
    if change == 'rewrite': lineage.write_bytes(lineage.read_bytes() + b'\n')
    else: lineage.unlink()
    with pytest.raises(MatrixSourceChanged):
        preview_owned_matrix(derived, dict(source=p['source'], operations=[], page=0, page_size=50))


def test_lineage_changed_during_decode_rejected(tmp_path, monkeypatch):
    import ml_lab.data.matrix_registration as registration
    path = fixture(tmp_path)
    derived = Path(register_owned_matrix(path, request(path), project_root=tmp_path)['path'])
    lineage = Path(str(derived) + '.provenance.json')
    decode = registration.decode_working_matrix_export
    def changed(payload):
        result = decode(payload)
        lineage.write_bytes(lineage.read_bytes() + b'\n')
        return result
    monkeypatch.setattr(registration, 'decode_working_matrix_export', changed)
    with pytest.raises(ValueError, match='changed during resolution'):
        read_registered_matrix(derived)


def test_long_path_header_survives_registration(tmp_path):
    path = tmp_path/'long.csv'
    title = '/report/' + 'nested_population/' * 80 + 'measurement'
    with path.open('w', newline='') as f:
        csv.writer(f).writerows([[title, 'count'], ['1.25','1'], ['2.75','2'], ['3.25','3']])
    before = path.read_bytes(); p = preview_owned_matrix(path)
    ids = [c['id'] for c in p['columns']]
    assert p['columns'][0]['title'] == title
    q = dict(source=p['source'], working_source=p['working_source'], operations=[], column_ids=ids[::-1],
             row_ids=None, format='csv')
    out = Path(register_owned_matrix(path,q,project_root=tmp_path)['path'])
    s = resolve_matrix_source(out)
    assert [c['title'] for c in s['columns']] == ['count', title]
    assert [c['id'] for c in s['columns']] == ids[::-1]
    assert s['rows'] == p['rows'] and path.read_bytes() == before


def test_conflicting_manifest_added_during_decode_rejected(tmp_path, monkeypatch):
    import ml_lab.data.matrix_registration as registration
    path = fixture(tmp_path)
    derived = Path(register_owned_matrix(path, request(path), project_root=tmp_path)['path'])
    decode = registration.decode_working_matrix_export
    def changed(payload):
        result = decode(payload)
        Path(str(derived) + '.collection.json').write_text('{}')
        return result
    monkeypatch.setattr(registration, 'decode_working_matrix_export', changed)
    with pytest.raises(ValueError, match='changed during resolution'):
        read_registered_matrix(derived)
