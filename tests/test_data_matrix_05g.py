"""Registered universal matrices are reusable scientific inputs, not raw CSV."""
import csv
import json
from pathlib import Path

import pytest

shared = pytest.importorskip('pah_shared')
from ml_lab.data import (preview_owned_matrix, register_owned_matrix, read_dataset_frame,
                         profile_file, compare_files, export_working_matrix)
from ml_lab.data.matrix_registration import matrix_manifest_path, read_registered_matrix
from ml_lab.data.feature_explorer import suggested_role
from ml_lab.data.scientific_inputs import read_model_table, numeric_model_columns
from ml_lab.experiments import (ExperimentStore, select_experiment_dataset,
                                prepare_model_handoff, configure_experiment_model,
                                run_configured_experiment)
from ml_lab.experiments.datasets import DatasetSelectionError
from ml_lab.ui.structured_workbench import read_source
from ml_lab.structured import StructuredContractError


def publish(root, *, categorical=False, fmt='tsv', label=False):
    path = root / 'source.csv'
    with path.open('w', newline='') as handle:
        csv.writer(handle).writerows([['measurement', 'start_time', 'end_time', 'category'],
            *[[str(i + .25), '08:00:00', f'08:{i:02d}:00', (r'\N', 'NA', '')[i % 3] if label else str(i % 3)]
              for i in range(12)]])
    p = preview_owned_matrix(path)
    m, start, end, cat = [c['id'] for c in p['columns']]
    ops = [dict(op='derive_duration', start_column=start, end_column=end, column_id='elapsed',
                title='Duration', input_mode='time_of_day', unit='seconds', negative_policy='missing')]
    if categorical:
        ops.append(dict(op='declare_type', column_id=cat, statistical_type='nominal'))
    w = preview_owned_matrix(path, dict(source=p['source'], operations=ops, page=0, page_size=50))
    q = dict(source=p['source'], working_source=w['working_source'], operations=w['operations'],
             column_ids=['elapsed', m, cat], row_ids=None, format=fmt)
    return Path(register_owned_matrix(path, q, project_root=root)['path']), path


@pytest.mark.parametrize('fmt', ['csv', 'tsv'])
def test_six_model_loaders_and_lossless_labels(tmp_path, fmt):
    from ml_lab.classification.data import load_csv_dataset as classify
    from ml_lab.regression.data import load_csv_dataset as regress
    from ml_lab.clustering.data import load_csv_dataset as cluster
    from ml_lab.representation.data import load_csv_features as represent
    from ml_lab.energy_based.training.data import load_csv_features as energy
    from ml_lab.generative.gan.data import load_csv_features as gan
    path, original = publish(tmp_path, categorical=True, label=True, fmt=fmt)
    before = original.read_bytes()
    x, y = classify([path], label_column='category')
    assert list(x.columns) == ['Duration', 'measurement']
    assert list(y[:3]) == [r'\N', 'NA', '']
    assert x.iloc[2].tolist() == [120, 2.25]
    cx, cy = cluster([path], label_column='category')
    assert cx.equals(x) and cy.equals(y)
    for loader in (represent, energy, gan):
        features = loader([path], exclude_columns=['category'])
        assert features.shape == (12, 2) and features.iloc[-1].tolist() == [660, 11.25]
        with pytest.raises(ValueError, match='numeric'):
            loader([path])
    # Regression uses a separate numeric target table, not a declared category.
    numeric_root = tmp_path / 'numeric'; numeric_root.mkdir()
    numeric_path, _ = publish(numeric_root, categorical=False, label=False, fmt=fmt)
    rx, ry = regress([numeric_path], target_columns='Duration')
    assert ry.iloc[-1] == 660 and rx.iloc[0]['category'] == 0
    with pytest.raises(ValueError, match='must be numeric'):
        regress([path], target_columns='Duration')
    with pytest.raises(ValueError, match='declared nominal'):
        regress([path], target_columns='category')
    assert original.read_bytes() == before
    assert read_dataset_frame(path).iloc[0].tolist() == [0, '0.25', r'\N']
    matrix_manifest_path(path).unlink()
    for loader in (classify, regress, cluster, represent, energy, gan):
        with pytest.raises((OSError, ValueError)):
            loader([path])


def test_profile_declarations_and_model_handoff(tmp_path):
    path, _ = publish(tmp_path, categorical=True)
    profile = profile_file(path)
    columns = {c.name: c for c in profile.columns}
    assert columns['Duration'].detail_summary['unit'] == 'seconds'
    assert suggested_role(columns['Duration']) == 'continuous'
    assert columns['category'].inferred_type == 'categorical'
    assert columns['category'].detail_summary['declared_statistical_type'] == 'nominal'
    assert suggested_role(columns['category']) == 'discrete'
    assert not columns['category'].numeric_summary
    assert profile.to_record()['matrix_manifest_sha256'] == read_registered_matrix(path)[2]
    from ml_lab.structured import estimate_information
    obj, _ = read_source(tmp_path, path.relative_to(tmp_path).as_posix(), 'auto')
    cmi = estimate_information(obj, measure='conditional_mutual_information', x='measurement', y='Duration',
                               given=['category'], bins={'Duration': {'mode':'equal_width', 'bins':2}})
    assert cmi['status'] == 'ok' and cmi['support']['included_rows'] == 12
    store = ExperimentStore(tmp_path)
    experiment = select_experiment_dataset(store, path, feature_columns=['Duration', 'measurement'], target_columns=['category'])
    for task in ('classification', 'clustering'):
        handoff = prepare_model_handoff(store, experiment['experiment_id'], task)
        assert handoff['payload']['X'][3] == [180, 3.25]
        assert handoff['payload']['y' if task == 'classification' else 'y_true'][:3] == ['0','1','2']
        assert handoff['dataset_ref']['matrix_manifest']
    invalid = select_experiment_dataset(store, path, feature_columns=['category'])
    with pytest.raises(DatasetSelectionError, match='declared nominal'):
        prepare_model_handoff(store, invalid['experiment_id'], 'representation')
    frame = read_dataset_frame(path)
    with pytest.raises(ValueError, match='declared nominal'):
        numeric_model_columns(frame, ['category'])


def test_configured_pca_registers_matrix_manifest(tmp_path):
    path, _ = publish(tmp_path, categorical=True)
    store = ExperimentStore(tmp_path)
    selected = select_experiment_dataset(store, path, feature_columns=['Duration', 'measurement'])
    for task in ('representation', 'gan', 'rbm'):
        handoff = prepare_model_handoff(store, selected['experiment_id'], task)
        assert handoff['payload']['X'][5] == [300, 5.25]
    configured = configure_experiment_model(store, selected['experiment_id'], family='representation', method='pca',
                                            settings={'config': {'n_components': 1}}, expected_revision=selected['revision'])
    result = run_configured_experiment(store, configured['experiment_id'], seed=37)
    assert result['status'] == 'succeeded'
    artifact = next(a for a in result['artifacts'] if a['path'].endswith('.matrix.json'))
    assert artifact['role'] == 'input' and artifact['kind'] == 'manifest'
    assert artifact['sha256'] == selected['dataset_ref']['matrix_manifest']['sha256']
    assert store.artifacts.verify(artifact['artifact_id'])['status'] == 'valid'
    from ml_lab.experiments import optimize_configured_experiment, generate_synthetic_dataset
    plan = {'parameter': 'config.n_components', 'lower': 1, 'upper': 2,
            'metric': 'rmse', 'goal': 'minimize', 'population_size': 2, 'iterations': 0, 'seed': 9}
    optimized = optimize_configured_experiment(store, configured['experiment_id'], plan,
                                               expected_revision=configured['revision'])
    generated = generate_synthetic_dataset(store, configured['experiment_id'],
                                           {'method': 'bootstrap', 'count': 5, 'seed': 7},
                                           expected_revision=configured['revision'])
    for run in (optimized, generated):
        assert run['status'] == 'succeeded'
        assert any(a['path'].endswith('.matrix.json') and a['sha256'] == artifact['sha256']
                   for a in store.artifacts.list_for_run(run['run_id']))


def manual_matrix(root, filename, *, absent=True, declaration='nominal'):
    s = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'fixture', 'revision': 'r1'},
         'columns': [{'id': 'v', 'title': '/report/Value', 'kind': 'text', 'statistical_type': declaration},
                     {'id': 'c', 'title': 'Origin', 'kind': 'text'},
                     {'id': 'n', 'title': '/report/Duration', 'kind': 'number', 'statistical_type': 'duration', 'unit': 'seconds'}],
         'rows': [{'id': f'r{i}', 'values': {'v': v, 'c': 'source.xml', 'n': i*1.5}}
                  for i, v in enumerate([None, '', r'\N', 'NA'])] +
                 [{'id': 'r4', 'values': {'c': 'source.xml', 'n': 6.0, **({} if absent else {'v': None})}}],
         'capabilities': {'select': True, 'export': True, 'transform': True}}
    preview = shared.matrix_workbench_preview(s, {'source': s['source'], 'operations': [], 'page': 0, 'page_size': 1})
    q = dict(source=s['source'], working_source=preview['working_source'], operations=[],
             column_ids=['v','c','n'], row_ids=None, format='csv')
    result = export_working_matrix(s,q)
    result['manifest']['predictor_metadata_ids'] = ['c']
    path = root / filename
    path.write_bytes(result['text'].encode('utf-8'))
    matrix_manifest_path(path).write_text(json.dumps(result['manifest']))
    return path


def test_structured_intake_keeps_cell_states_and_identity(tmp_path):
    path = manual_matrix(tmp_path, 'matrix.csv')
    obj, meta = read_source(tmp_path, path.name, 'auto')
    assert meta['detected_adapter'] == 'header_hierarchy' and meta['rows'] == 5
    assert [r['observation_id'] for r in obj.observations] == [f'r{i}' for i in range(5)]
    values = [r['values']['/report/Value'] for r in obj.observations]
    assert [v['status'] for v in values] == ['explicit_null','empty','present','present','missing']
    assert values[2]['value'] == r'\N' and values[3]['value'] == 'NA'
    assert obj.observations[1]['values']['/report/Duration']['value'] == 1.5
    assert 'Origin' not in meta['variables']
    assert obj.observations[0]['source_ref']['matrix_metadata']['c']['value'] == 'source.xml'
    assert any(n['attributes'].get('matrix_column_id') == 'n' and n['attributes']['unit'] == 'seconds' for n in obj.nodes)
    from ml_lab.structured import estimate_information
    report = estimate_information(obj, measure='entropy', x='/report/Value')
    assert report['support']['aligned_rows'] == 5 and report['support']['included_rows'] == 3
    assert report['value'] == pytest.approx(1.5849625007)
    mi = estimate_information(obj, measure='mutual_information', x='/report/Value', y='/report/Duration',
                              bins={'/report/Duration': {'mode':'equal_width', 'bins':2}})
    assert mi['status'] == 'ok' and mi['support']['included_rows'] == 3
    assert read_source(tmp_path, path.name+'.matrix.json', 'auto', meta['sha256'])[0].object_id == obj.object_id
    assert read_source(tmp_path, path.name, 'tabular')[1]['sha256'] != meta['sha256']
    manual_matrix(tmp_path, path.name, declaration='ordinal')
    with pytest.raises(StructuredContractError, match='changed'):
        read_source(tmp_path, path.name, 'auto', meta['sha256'])


def test_comparison_checks_manifest_and_distinct_missingness(tmp_path):
    left = manual_matrix(tmp_path, 'left.csv')
    right = manual_matrix(tmp_path, 'right.csv', absent=False)
    assert left.read_bytes() == right.read_bytes()
    result = compare_files(left,right)
    assert not result['relationship']['exact_duplicate']
    assert result['row_comparison']['shared_row_instances'] == 4
    assert not result['row_comparison']['content_equivalent']
    assert result['left']['matrix_manifest_sha256'] != result['right']['matrix_manifest_sha256']
    profile = profile_file(left, max_rows=2)
    column = next(c for c in profile.columns if c.name == '/report/Value')
    assert column.detail_summary['full_source_missingness'] == {'absent':1,'explicit_null':1,'empty':1}
    assert column.detail_summary['matrix_column_id'] == 'v'
    frame = read_model_table(left)
    assert 'Origin' not in frame.columns
    assert frame.iloc[2]['/report/Value'] == r'\N'


def test_raw_csv_legacy_read_unchanged(tmp_path):
    path = tmp_path/'legacy.csv'
    path.write_text('x,y\n1,NA\n2,A\n')
    frame = read_model_table(path)
    assert frame['x'].tolist() == [1,2] and frame['y'].isna().sum() == 1
