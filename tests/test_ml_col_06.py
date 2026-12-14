"""ML-COL-06: source collection through verified population and scientific reuse."""
import json
from pathlib import Path

import pytest

from ml_lab import data
from ml_lab.data.xml_population_matrix import discover_collection_manifest, collection_population_inventory
from ml_lab.data.xml_collection_export import materialize_xml_collection, preview_xml_collection_export
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_collection_recipe import prepare_full_xml_collection_recipe
from ml_lab.data.matrix_owner import MatrixSourceError
from ml_lab.data.matrix_registration import read_registered_matrix
from ml_lab.experiments import (ExperimentStore, create_workbench_instance, get_workbench_instance,
                                select_workbench_dataset, select_experiment_dataset,
                                configure_experiment_model, run_configured_experiment)
from ml_lab.experiments.datasets import describe_selection, DatasetSelectionError
from ml_lab.ui.structured_workbench import read_source
from ml_lab.structured import estimate_information, StructuredContractError


def publish(root, exporter, suffix):
    src = root / 'inputs'
    src.mkdir()
    (src / 'a.xml').write_text('''<report site="A"><rows><row><x>1</x><y>2</y><event><status>ok</status></event><event><status/></event></row><row><x>3</x><y>4</y><event/></row></rows></report>''')
    (src / 'b.xml').write_text('''<report site="B"><rows><row><x>5</x><y>6</y><event><status>\\N</status></event></row><row><x>7</x><y>8</y></row></rows></report>''')
    before = {p: p.read_bytes() for p in src.iterdir()}
    inventory = data.inventory_xml_collection(src)
    report = data.compare_xml_collection(inventory)
    _, recipe = prepare_full_xml_collection_recipe(inventory, report, ['a.xml', 'b.xml'])
    assert recipe['record_root_canonical_path'] == '/report'
    preview = preview_xml_collection_export(recipe)
    assert len(preview['rows']) == 2
    output = root / 'analysis/data' / ('collection__group.' + suffix)
    exporter(recipe, output, confirm=True, artifact_project_root=root)
    manifest = output.with_suffix(output.suffix + '.collection.json')
    populations = {p['structural_path']: Path(p['path']) for p in collection_population_inventory(manifest)['populations']}
    return manifest, populations, before


def finalize_request(preview, columns, ops=(), fmt='tsv'):
    return dict(source=preview['source'], working_source=preview['working_source'], operations=list(ops),
                column_ids=columns, row_ids=None, format=fmt)


@pytest.mark.parametrize('exporter,suffix', [(materialize_xml_collection,'csv'),(materialize_xml_collection_scaled,'tsv')])
def test_collection_to_registered_matrix_and_analysis(tmp_path, exporter, suffix):
    manifest, members, before = publish(tmp_path, exporter, suffix)
    published_before = {p: p.read_bytes() for p in manifest.parent.iterdir() if p.is_file()}
    events = members['/report/rows/row/event']
    measurements = members['/report/rows/row']
    assert discover_collection_manifest(events) == manifest
    # Direct and explicit routes must resolve the same authoritative source.
    p = data.preview_owned_matrix(events)
    assert p == data.preview_owned_matrix(events, collection_manifest=manifest)
    status = next(c['id'] for c in p['columns'] if c['title']=='status')
    assert [r['values'][status] for r in p['rows']] == ['ok','',None,r'\N']
    with pytest.raises(DatasetSelectionError, match='related population matrix'):
        describe_selection(ExperimentStore(tmp_path), events)
    from ml_lab.data.matrix_edits import commit_matrix_draft, MatrixDraftError
    with pytest.raises(MatrixDraftError, match='universal matrix'):
        commit_matrix_draft(events, output_root=tmp_path/'legacy', expected_sha256=p['source']['file_sha256'],
                            edits=[{'row':1,'column':0,'value':'changed'}])
    # A direct child selection in Structural Uncertainty retains topology, not literal encoding tokens.
    original, metadata = read_source(tmp_path, events.relative_to(tmp_path).as_posix(), 'auto')
    assert metadata['population_id'] == p['source']['collection_population']
    assert {r['values']['status']['status'] for r in original.observations} == {'present','empty','missing'}
    assert len(original.observations) == 4
    exported = data.finalize_owned_matrix(events, finalize_request(p,[status]))
    saved = Path(data.register_owned_matrix(events, finalize_request(p,[status]), project_root=tmp_path)['path'])
    reopened, companion, _ = read_registered_matrix(saved)
    assert companion == exported['manifest']
    assert [r['values'][status] for r in reopened['rows']] == ['ok','',None,r'\N']
    assert len(companion['xml_population_origin']['links']) == 4
    assert all(link['parent_record_id'] for link in companion['xml_population_origin']['links'])
    store = ExperimentStore(tmp_path)
    instance = create_workbench_instance(store)
    active = select_workbench_dataset(store, instance['instance_id'], saved, expected_generation=instance['generation'])
    loaded = get_workbench_instance(ExperimentStore(tmp_path), instance['instance_id'])
    assert loaded['active_dataset'] == active['active_dataset']
    assert data.profile_file(saved).profiled_row_count == 4
    obj, _ = read_source(tmp_path, saved.relative_to(tmp_path).as_posix(), 'auto')
    result = estimate_information(obj, measure='entropy', x='status')
    assert result['status'] == 'ok' and result['support']['included_rows'] == 3
    # A distinct related population can be reordered, persisted and used for PCA.
    m = data.preview_owned_matrix(measurements)
    fields = {c['title']:c['id'] for c in m['columns']}
    q = finalize_request(m, [fields['y'], fields['x']], fmt='csv')
    numeric = Path(data.register_owned_matrix(measurements, q, project_root=tmp_path)['path'])
    selection = select_experiment_dataset(store, numeric, feature_columns=['y','x'])
    config = configure_experiment_model(store, selection['experiment_id'], family='representation', method='pca',
        settings={'config': {'n_components': 1}}, expected_revision=selection['revision'])
    run = run_configured_experiment(store, config['experiment_id'], seed=1)
    assert run['status'] == 'succeeded'
    assert all(path.read_bytes()==raw for path,raw in {**before, **published_before}.items())


def test_manifest_discovery_is_not_filename_only_and_rejects_stale_binding(tmp_path):
    manifest, members, _ = publish(tmp_path, materialize_xml_collection, 'csv')
    events = members['/report/rows/row/event']
    ordinary = manifest.parent / 'collection__group__unrelated.csv'
    ordinary.write_text('state,value\n\\N,1\n')
    assert discover_collection_manifest(ordinary) is None
    p = data.preview_owned_matrix(ordinary, header_mode='present')
    assert p['rows'][0]['values'][p['columns'][0]['id']] == r'\N'
    preview = data.preview_owned_matrix(events)
    manifest.write_bytes(manifest.read_bytes()+b'\n')
    with pytest.raises(MatrixSourceError, match='revision changed'):
        data.finalize_owned_matrix(events, finalize_request(preview,[preview['columns'][-1]['id']]))
    original_bytes = manifest.read_bytes()
    manifest.unlink()
    with pytest.raises(MatrixSourceError, match='binding changed'):
        data.finalize_owned_matrix(events, finalize_request(preview,[preview['columns'][-1]['id']]))
    other = manifest.with_name('other.json')
    other.write_bytes(original_bytes)
    manifest.symlink_to(other)
    with pytest.raises(MatrixSourceError, match='regular local sibling'):
        data.preview_owned_matrix(events)
    manifest.unlink()
    manifest.write_text('{bad json')
    with pytest.raises(ValueError, match='candidate collection manifest'):
        data.preview_owned_matrix(events)
    with pytest.raises(StructuredContractError, match='companion'):
        read_source(tmp_path,events.relative_to(tmp_path).as_posix(),'auto')


def test_direct_member_rejects_conflicting_manifests(tmp_path):
    manifest, members, _ = publish(tmp_path, materialize_xml_collection, 'tsv')
    events = members['/report/rows/row/event']
    doc = json.loads(manifest.read_bytes())
    child = next(t for t in doc['child_datasets'] if t['path']==str(events))
    duplicate = events.with_suffix(events.suffix+'.collection.json')
    duplicate.write_text(json.dumps({**doc,'main_dataset':child,'child_datasets':[]}))
    with pytest.raises(ValueError, match='Conflicting'):
        discover_collection_manifest(events)


def test_direct_child_matrix_route_uses_verified_binding(tmp_path):
    flask = pytest.importorskip('flask')
    import html
    import re
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.artifacts import resolve_internal_artifact
    manifest, members, _ = publish(tmp_path, materialize_xml_collection, 'csv')
    relative = manifest.relative_to(tmp_path).as_posix()
    artifact = resolve_internal_artifact(tmp_path, primary_path=relative)
    app = flask.Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='col06',experiment_project_root=tmp_path),url_prefix='/module')
    client = app.test_client()
    chooser = client.get('/module/workbench/artifacts/collection-populations',query_string={
        'primary_path':relative,'artifact_id':artifact.descriptor.artifact_id},follow_redirects=True)
    assert chooser.status_code == 200
    links = re.findall(r'href="([^\"]+/matrix\?collection_token=[^\"]+)"', chooser.get_data(as_text=True))
    assert len(links)==3
    direct = html.unescape(links[-1]).split('?',1)[0]
    page = client.get(direct)
    assert page.status_code == 200
    markup = page.get_data(as_text=True)
    url = html.unescape(re.search(r'data-workbench-url="([^\"]+)"',markup).group(1))
    assert 'collection_token=' in url
    p = client.get(url).get_json()
    assert p['source']['collection_population'] == data.preview_owned_matrix(members['/report/rows/row/event'])['source']['collection_population']
    assert p['profile']['coverage']['row_count']==4
    assert client.get(direct+'?header_mode=absent').status_code==400
    # A direct generic source page must route to the bound matrix, not raw CSV.
    assert client.get(direct.removesuffix('/matrix'),follow_redirects=True).status_code==200
