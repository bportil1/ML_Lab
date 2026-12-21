"""HDM-10: producer-verified XML links, nested/repeated output, fail closed."""
import copy
import json
from pathlib import Path
import pytest

from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_population_matrix import collection_population_inventory
from ml_lab.data.xml_linked_datamatrix import (open_verified_xml_linked_datamatrix,
                                                browse_xml_linked_datamatrix)
from pah_shared import validate_linked_extraction, browse_linked_extraction
from test_wcs10_recursive_xml_publication import fixture


def build(tmp_path, *, explode=False, nested=False):
    recipe, sources = fixture(tmp_path,explode=explode,nested=nested)
    out=tmp_path/'analysis'/'combined.csv';out.parent.mkdir()
    manifest=materialize_xml_collection(recipe,out,confirm=True)
    return Path(str(out)+'.collection.json'),sources,manifest


def test_verified_recursive_xml_link_navigation_and_detached_extraction(tmp_path):
    manifest,sources,_=build(tmp_path)
    overview=browse_xml_linked_datamatrix(manifest,{'mode':'overview','limit':1})
    assert overview['total']==3 and overview['next_offset']==1
    source=overview['source']; root=overview['items'][0]['node_id']
    page=browse_xml_linked_datamatrix(manifest,{'mode':'children','source':source,'parent_node_id':root})
    assert page['total']==2
    measurement=page['items'][0]['node_id']
    events=browse_xml_linked_datamatrix(manifest,{'mode':'children','source':source,'parent_node_id':measurement})
    assert events['total']==2
    event=events['items'][1]['node_id']
    detail=browse_xml_linked_datamatrix(manifest,{'mode':'node','source':source,'node_id':event})
    assert detail['rows'][0]['cells']['status'] is None
    assert detail['rows'][0]['null_reasons']['status']=='explicit_xsi_nil'
    artifact=browse_xml_linked_datamatrix(manifest,{'mode':'extract','source':source,'node_id':root})
    assert len(validate_linked_extraction(artifact)['nodes'])==6
    assert browse_linked_extraction(artifact,node_id=measurement)['total']==2
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()}==sources
    with pytest.raises(ValueError,match='Stale'):
        browse_xml_linked_datamatrix(manifest,{'mode':'extract','source':{**source,'revision':'bad'},'node_id':root})


def test_exploded_outputs_keep_one_occurrence_and_original_child_ids(tmp_path):
    manifest,_,_=build(tmp_path,explode=True)
    index=open_verified_xml_linked_datamatrix(manifest)
    main=index.children()['items']
    assert len(main)==3
    a=main[0]['node_id']
    assert index.node(a)['row_count']==2
    assert index.children(a)['total']==2
    assert index.extract(a)['nodes'][0]['row_count']==2
    assert len(index.extract(a)['nodes'])==6


def test_keep_nested_remains_exact_serialized_cell(tmp_path):
    manifest,_,_=build(tmp_path,nested=True)
    index=open_verified_xml_linked_datamatrix(manifest)
    entry=index.node(index.children()['items'][0]['node_id'])
    assert len(json.loads(entry['rows'][0]['cells']['flag']))==2
    assert entry['rows'][0]['cells']['__source_nested_occurrences']


def test_manifest_tampering_and_absent_relationships_fail_closed(tmp_path):
    manifest,_,_=build(tmp_path)
    original=json.loads(manifest.read_text())
    original['relationships']['children'][-1]['parent_table']='main'
    manifest.write_text(json.dumps(original))
    with pytest.raises(ValueError): open_verified_xml_linked_datamatrix(manifest)
    # A legacy manifest cannot be promoted into a linked tree by adding
    # path-shaped names or bypassing producer relationship verification.


def test_portable_export_uses_standard_hdm09_artifact_and_reopens(tmp_path):
    from pah_shared import validate_hierarchical_portable
    from ml_lab.data.xml_linked_datamatrix import make_xml_linked_portable
    from ml_lab.data.hierarchical_publication import (
        publish_hierarchical_portable, read_published_hierarchical_artifact)
    manifest,original,_=build(tmp_path,explode=True)
    index=open_verified_xml_linked_datamatrix(manifest)
    node=index.children()['items'][0]['node_id']
    bundle=browse_xml_linked_datamatrix(manifest,{'mode':'portable_extract',
        'source':index.source,'node_id':node})
    assert bundle['schema']=='pah-shared.hierarchical-portable@1'
    verified=validate_hierarchical_portable(bundle)
    assert verified['kind']=='extraction' and verified['matrix'] is None
    tree=json.loads(verified['extraction']['roots'][0]['json_text'])
    assert len(tree['output_rows'])==2 and len(tree['children'])==2
    assert sum(len(x['children']) for x in tree['children'])==3
    receipt=publish_hierarchical_portable(bundle,project_root=tmp_path)
    reopened=read_published_hierarchical_artifact(receipt['path'],project_root=tmp_path)
    assert reopened['bundle']==verified
    assert {p.name:p.read_bytes() for p in (tmp_path/'inputs').iterdir()}==original


def test_changed_table_checksum_is_rejected(tmp_path):
    manifest,_,m=build(tmp_path)
    target=Path(m['child_datasets'][0]['path'])
    target.write_bytes(target.read_bytes()+b'\n')
    with pytest.raises(ValueError):open_verified_xml_linked_datamatrix(manifest)
