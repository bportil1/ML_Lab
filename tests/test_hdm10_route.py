"""Signed owner route; optional Flask available in the deployment environment."""
import re
from pathlib import Path
import pytest
from ml_lab.data.xml_collection_export import materialize_xml_collection
from test_wcs10_recursive_xml_publication import fixture


def test_signed_collection_hierarchy_route_and_shared_asset(tmp_path):
    flask=pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    recipe,_=fixture(tmp_path)
    out=tmp_path/'analysis'/'combined.csv';out.parent.mkdir()
    materialize_xml_collection(recipe,out,confirm=True,artifact_project_root=tmp_path)
    mp=Path(str(out)+'.collection.json')
    app=flask.Flask(__name__);app.config['TESTING']=True
    app.register_blueprint(create_ui_blueprint(name='hdm10',experiment_project_root=tmp_path),url_prefix='/module')
    client=app.test_client()
    from ml_lab.artifacts import resolve_internal_artifact
    relative=str(mp.relative_to(tmp_path))
    artifact=resolve_internal_artifact(tmp_path,primary_path=relative)
    page=client.get('/module/workbench/artifacts/collection-populations',query_string={
        'primary_path':relative,'artifact_id':artifact.descriptor.artifact_id},follow_redirects=True)
    assert page.status_code==200
    html=page.get_data(as_text=True)
    assert 'hdm-linked-collection' in html and 'linked_datamatrix_viewer.mjs' in html
    endpoint=re.search('data-hierarchy-url="([^"]+)"',html).group(1)
    import html as htmlmod
    endpoint=htmlmod.unescape(endpoint)
    asset=client.get('/module/pah-shared/linked_datamatrix_viewer.mjs')
    assert asset.status_code==200
    overview=client.post(endpoint,json={'mode':'overview'}).get_json()
    assert overview['total']==3
    node=overview['items'][0]['node_id']
    source=overview['source']
    assert client.post(endpoint,json={'mode':'node','source':source,'node_id':node}).status_code==200
    extraction=client.post(endpoint,json={'mode':'extract','source':source,'node_id':node})
    assert extraction.status_code==200 and extraction.get_json()['scope']=='detached_unpublished'
    assert client.post(endpoint,json={'mode':'node','source':{**source,'revision':'stale'},'node_id':node}).status_code==409
    assert client.post('/module/data/collection/forged/hierarchy',json={'mode':'overview'}).status_code==404
