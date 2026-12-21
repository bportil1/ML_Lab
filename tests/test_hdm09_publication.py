"""HDM-09: project-only save, import, rebinding and corruption rejection."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).parent))
from test_hdm08_projection import extracted, plan
from ml_lab.data.hierarchical_publication import (
    publish_owned_hierarchical_selection, publish_hierarchical_portable,
    read_published_hierarchical_artifact, browse_published_hierarchical_artifact,
    import_local_hierarchical_bundle, list_published_hierarchical_artifacts,
)
from ml_lab.data.matrix_owner import MatrixSourceChanged, MatrixSourceError
from pah_shared import make_hierarchical_portable


def published(root,kind='projection',fmt='csv'):
    path,a=extracted(root)
    args=({'plan':plan(a,['attribute6','attribute3'],[{'index':3},{'index':0}])}
          if kind=='projection' else {'root_index':0} if kind=='child' else {})
    result=publish_owned_hierarchical_selection(path,a,project_root=root,kind=kind,
        header_mode='present',companion_format=fmt if kind!='extraction' else None,
        nested='json',**args)
    return path,a,args,result


def test_project_save_reopen_projection_with_nested_cells_and_source_unchanged(tmp_path):
    path,a,args,receipt=published(tmp_path)
    original=path.read_bytes()
    assert receipt['published'] and not receipt['registered'] and not receipt['scalar_table_v1']
    assert receipt['rows']==2 and receipt['columns']==['attribute6','attribute3']
    opened=read_published_hierarchical_artifact(receipt['path'],project_root=tmp_path)
    assert opened['bundle']['plan']==args['plan']
    assert opened['bundle']['matrix']['rows'][0]['cells'][opened['bundle']['matrix']['columns'][0]['id']]['json_text']=='["TEST passed."]'
    full=browse_published_hierarchical_artifact(receipt['path'],{'mode':'projection_materialize'},project_root=tmp_path)
    assert full==opened['bundle']['matrix']
    row=full['rows'][0];col=full['columns'][0]
    rebind=browse_published_hierarchical_artifact(receipt['path'],{
        'mode':'projection_browse','root_index':row['root_index'],'row_segment':row['segment'],
        'column_key':col['key'],
        'browse':{'mode':'open','source':full['source'],'row_id':row['id'],'column_id':col['id']}},
        project_root=tmp_path)
    assert rebind['original_text']=='["TEST passed."]'
    assert path.read_bytes()==original
    assert sorted(x.name for x in Path(receipt['path']).parent.iterdir())==['bundle.hdm.json','manifest.json','matrix.csv']
    # A saved projection reopens independently after original source changes.
    path.write_bytes(original+b'new,[],changed\n')
    assert browse_published_hierarchical_artifact(receipt['path'],{'mode':'projection_materialize'},
             project_root=tmp_path)==full
    with pytest.raises(MatrixSourceChanged):
        publish_owned_hierarchical_selection(path,a,project_root=tmp_path,kind='projection',
              plan=args['plan'],header_mode='present')


def test_extraction_only_and_child_matrix_reopen(tmp_path):
    path,a,_,receipt=published(tmp_path,'extraction',fmt=None)
    assert receipt['rows'] is None and receipt['companion_path'] is None
    reopened=browse_published_hierarchical_artifact(receipt['path'],{
        'mode':'detached','browse':{'mode':'open','root_index':0,
          'source':a['derived_source'],'row_id':'extracted-root-0','column_id':'value'}},project_root=tmp_path)
    assert reopened['json_kind']=='array'
    with pytest.raises(MatrixSourceError):
        browse_published_hierarchical_artifact(receipt['path'],{'mode':'child_materialize','root_index':0},project_root=tmp_path)
    _,_,_,child=published(tmp_path,'child')
    assert browse_published_hierarchical_artifact(child['path'],{'mode':'child_materialize','root_index':0},
             project_root=tmp_path)['row_count']==4


def test_manifest_bundle_and_companion_corruption_rejected(tmp_path):
    _,_,_,receipt=published(tmp_path)
    folder=Path(receipt['path']).parent
    for name in ('matrix.csv','bundle.hdm.json','manifest.json'):
        original=(folder/name).read_bytes()
        (folder/name).write_bytes(original+b'broken')
        with pytest.raises((MatrixSourceChanged,ValueError,json.JSONDecodeError)):
            read_published_hierarchical_artifact(receipt['path'],project_root=tmp_path)
        (folder/name).write_bytes(original)
        assert read_published_hierarchical_artifact(receipt['path'],project_root=tmp_path)['bundle']


def test_project_boundary_symlinks_and_source_reauth(tmp_path):
    inside=tmp_path/'project';inside.mkdir()
    outside=tmp_path/'outside';outside.mkdir()
    _,a=extracted(inside)
    bundle=make_hierarchical_portable(a,kind='child',root_index=0)
    with pytest.raises(MatrixSourceError):
        publish_hierarchical_portable(bundle,project_root=inside,output_root=outside)
    (inside/'linked').symlink_to(outside,target_is_directory=True)
    with pytest.raises(MatrixSourceError):
        publish_hierarchical_portable(bundle,project_root=inside,output_root='linked/derived')
    receipt=publish_hierarchical_portable(bundle,project_root=inside)
    with pytest.raises(MatrixSourceError):
        read_published_hierarchical_artifact(receipt['path'],project_root=outside)
    saved=Path(receipt['path'])
    shortcut=saved.parent/'matrix.csv'
    shortcut.symlink_to(saved)
    assert read_published_hierarchical_artifact(receipt['path'],project_root=inside)['bundle']
    shortcut.unlink()
    (saved.parent/'manifest.json').unlink()
    (saved.parent/'manifest.json').symlink_to(outside/'unknown')
    with pytest.raises(MatrixSourceError):
        read_published_hierarchical_artifact(receipt['path'],project_root=inside)


def test_invalid_plan_no_partial_published_artifact(tmp_path):
    path,a=extracted(tmp_path)
    bad=plan(a,['attribute3']);bad['columns']=['nonexistent']
    with pytest.raises(ValueError):
        publish_owned_hierarchical_selection(path,a,project_root=tmp_path,kind='projection',
                         plan=bad,header_mode='present')
    out=tmp_path/'analysis/data/derived'
    assert not out.exists() or not list(out.iterdir())


def test_explicit_local_import_and_project_inventory(tmp_path):
    origin=tmp_path/'source-project';origin.mkdir()
    destination=tmp_path/'target-project';destination.mkdir()
    _,_,_,source_receipt=published(origin,'child')
    transferred=tmp_path/'bundle.hdm.json'
    transferred.write_bytes(Path(source_receipt['path']).read_bytes())
    copy=import_local_hierarchical_bundle(transferred,project_root=destination,
                                           companion_format='tsv',nested='json')
    assert copy['path']!=source_receipt['path']
    assert copy['companion_path'].endswith('.tsv')
    assert read_published_hierarchical_artifact(copy['path'],project_root=destination)['bundle']['kind']=='child'
    listing=list_published_hierarchical_artifacts(project_root=destination)
    assert len(listing['items'])==1 and listing['items'][0]['status']=='verified'
    # Corrupted entries are visible, never silently skipped.
    Path(copy['path']).write_bytes(b'corrupt')
    inventory=list_published_hierarchical_artifacts(project_root=destination)
    assert inventory['items'][0]['status']=='invalid'
    assert inventory['items'][0]['error']
    empty=tmp_path/'empty';empty.mkdir()
    assert not list_published_hierarchical_artifacts(project_root=empty)['items']


def test_import_requires_explicit_regular_portable_file(tmp_path):
    project=tmp_path/'project';project.mkdir()
    _,a=extracted(project)
    raw=make_hierarchical_portable(a)
    invalid=project/'arbitrary.json'
    invalid.write_text(json.dumps(raw))
    with pytest.raises(MatrixSourceError):
        import_local_hierarchical_bundle(invalid,project_root=project)
    selected=project/'bundle.hdm.json'
    selected.write_text(json.dumps(raw))
    bad=project/'linked.hdm.json';bad.symlink_to(selected)
    with pytest.raises(MatrixSourceError):
        import_local_hierarchical_bundle(bad,project_root=project)
    receipt=import_local_hierarchical_bundle(selected,project_root=project)
    assert receipt['kind']=='extraction' and receipt['published']
