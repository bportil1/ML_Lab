"""Related populations use one verified manifest and the shared matrix owner."""
import json
from pathlib import Path
import pytest

from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_population_matrix import collection_population_inventory
from ml_lab.data.xml_relational_export import RECORD_ID, OUTPUT_ID, PARENT_ID
from ml_lab.data.matrix_owner import resolve_matrix_source, preview_owned_matrix, finalize_owned_matrix, MatrixSourceError
from ml_lab.data.matrix_registration import register_owned_matrix, read_registered_matrix
from ml_lab.experiments.datasets import describe_selection
from ml_lab.experiments import ExperimentStore
from test_wcs10_recursive_xml_publication import fixture


def publication(tmp_path, exporter, suffix='csv', explode=False):
    recipe, original = fixture(tmp_path, explode=explode)
    target = tmp_path / 'analysis' / 'data' / ('collection.' + suffix)
    manifest = exporter(recipe, target, confirm=True, artifact_project_root=tmp_path)
    return target, Path(str(target) + '.collection.json'), manifest, original


def cell(snapshot, row, title):
    col = next(c for c in snapshot['columns'] if c['title'] == title)
    return row['values'][col['id']]


def export_request(preview, columns, operations=None):
    return {'source': preview['source'], 'working_source': preview['working_source'],
            'operations': operations or [], 'column_ids': columns, 'row_ids': None, 'format': 'tsv'}


@pytest.mark.parametrize('exporter', [materialize_xml_collection, materialize_xml_collection_scaled])
@pytest.mark.parametrize('suffix', ['csv','tsv'])
def test_population_inventory_and_stable_occurrence_links(tmp_path, exporter, suffix):
    main, manifest_path, manifest, original = publication(tmp_path, exporter, suffix, explode=True)
    report = collection_population_inventory(manifest_path)
    assert [(p['name'],p['parent_table'],p['row_count']) for p in report['populations']] == [
        ('main',None,4), ('measurements','main',3), ('events','measurements',4)]
    snapshots = {p['name']: resolve_matrix_source(p['path'], collection_manifest=manifest_path)
                 for p in report['populations']}
    main_s = snapshots['main']
    assert [r['id'] for r in main_s['rows']] == [cell(main_s,r,OUTPUT_ID) for r in main_s['rows']]
    assert len({cell(main_s,r,RECORD_ID) for r in main_s['rows']}) == 3
    for name, parent in [('measurements','main'),('events','measurements')]:
        s, par = snapshots[name], snapshots[parent]
        assert [r['id'] for r in s['rows']] == [cell(s,r,RECORD_ID) for r in s['rows']]
        assert {cell(s,r,PARENT_ID) for r in s['rows']} <= {cell(par,r,RECORD_ID) for r in par['rows']}
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()} == original


def test_child_matrix_publication_preserves_links_even_without_link_columns(tmp_path):
    _, mp, manifest, _ = publication(tmp_path, materialize_xml_collection)
    child = Path(next(t['path'] for t in manifest['child_datasets'] if t['name']=='events'))
    snapshot = resolve_matrix_source(child, collection_manifest=mp)
    status = next(c['id'] for c in snapshot['columns'] if c['title']=='status')
    parent = next(c['id'] for c in snapshot['columns'] if c['title']==PARENT_ID)
    preview = preview_owned_matrix(child, collection_manifest=mp)
    edits = [{'op':'set_cells','edits':[{'row_id':snapshot['rows'][0]['id'],'column_id':parent,'value':'bad'}]}]
    with pytest.raises(MatrixSourceError, match='read-only'):
        preview_owned_matrix(child, {'source':preview['source'],'operations':edits,'page':0,'page_size':50}, collection_manifest=mp)
    req = export_request(preview,[status])
    exported = finalize_owned_matrix(child,req,collection_manifest=mp)
    origin = exported['manifest']['xml_population_origin']
    assert origin['population']['parent_table']=='measurements'
    assert [x['row_id'] for x in origin['links']] == exported['manifest']['row_ids']
    assert all(x['parent_record_id'] for x in origin['links'])
    saved = register_owned_matrix(child,req,project_root=tmp_path,collection_manifest=mp)
    decoded, metadata, _ = read_registered_matrix(saved['path'])
    assert metadata['xml_population_origin']==origin
    assert [r['values'][status] for r in decoded['rows']]==['ok',None,'',None]
    assert describe_selection(ExperimentStore(tmp_path),saved['path'])['feature_columns']==['status']
    reopened = preview_owned_matrix(saved['path'])
    second = finalize_owned_matrix(saved['path'],export_request(reopened,[status]))
    assert second['manifest']['xml_population_origin']==origin
    # Metadata exclusions survive rename and publication.
    ops=[{'op':'rename_column','column_id':parent,'title':'Parent reference'}]
    changed=preview_owned_matrix(child,{'source':preview['source'],'operations':ops,'page':0,'page_size':50},collection_manifest=mp)
    saved2=register_owned_matrix(child,export_request(changed,[parent,status],ops),project_root=tmp_path,collection_manifest=mp)
    assert describe_selection(ExperimentStore(tmp_path),saved2['path'])['feature_columns']==['status']


def test_population_manifest_and_member_tampering_rejected(tmp_path):
    _, mp, manifest, _ = publication(tmp_path,materialize_xml_collection)
    original=mp.read_bytes()
    doc=json.loads(original)
    doc['relationships']['children'][-1]['parent_table']='main'
    mp.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='provenance'):
        collection_population_inventory(mp)
    child=Path(manifest['child_datasets'][-1]['path'])
    with pytest.raises(ValueError,match='provenance'):
        resolve_matrix_source(child,collection_manifest=mp)
    mp.write_bytes(original)
    child=Path(manifest['child_datasets'][-1]['path'])
    child.write_bytes(child.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='checksum'):
        collection_population_inventory(mp)


def test_bound_population_routes(tmp_path):
    flask = pytest.importorskip('flask')
    import html
    import re
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.artifacts import resolve_internal_artifact
    _, mp, _, _ = publication(tmp_path, materialize_xml_collection)
    # Use the verified artifact browser, not a client-supplied arbitrary path.
    relative = str(mp.relative_to(tmp_path))
    artifact = resolve_internal_artifact(tmp_path, primary_path=relative)
    app = flask.Flask(__name__)
    app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='populations',experiment_project_root=tmp_path),url_prefix='/module')
    c = app.test_client()
    page = c.get('/module/workbench/artifacts/collection-populations',query_string={
        'primary_path':relative,'artifact_id':artifact.descriptor.artifact_id},follow_redirects=True)
    assert page.status_code==200
    links = re.findall(r'href="([^"]+/matrix\?collection_token=[^"]+)"', page.get_data(as_text=True))
    assert len(links)==3
    matrix = c.get(html.unescape(links[-1]))
    assert matrix.status_code==200
    markup=matrix.get_data(as_text=True)
    workbench=html.unescape(re.search(r'data-workbench-url="([^"]+)"',markup).group(1))
    finalize=html.unescape(re.search(r'data-finalize-url="([^"]+)"',markup).group(1))
    p=c.get(workbench).get_json()
    assert p['source']['collection_population']=='events'
    assert p['profile']['coverage']['row_count']==4
    status=next(c['id'] for c in p['columns'] if c['title']=='status')
    output=c.post(finalize,json=export_request(p,[status]))
    assert output.status_code==200
    assert output.get_json()['manifest']['xml_population_origin']['population']['parent_table']=='measurements'
    assert c.get('/module/workbench/artifacts/collection-populations',query_string={
        'primary_path':relative,'artifact_id':'stale'}).status_code==400
