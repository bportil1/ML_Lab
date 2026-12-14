"""Collection recipe editing and explicit first-row interpretation."""
import json
from pathlib import Path

import pytest

from ml_lab import data
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe, prepare_full_xml_collection_recipe
from ml_lab.data.xml_recipe_catalog import (reopen_xml_recipe, save_xml_recipe_snapshot,
    read_xml_recipe_snapshot, rebuild_xml_recipe_catalog, list_xml_recipes)


def collection(tmp_path):
    root = tmp_path / 'input'; root.mkdir()
    for name in ('a.xml', 'b.xml'):
        (root / name).write_text('<report site="A"><row><x>1</x><event>ok</event><event>no</event></row><row><x>2</x></row></report>')
    inventory = data.inventory_xml_collection(root)
    report = data.compare_xml_collection(inventory)
    catalog, recipe = prepare_full_xml_collection_recipe(inventory, report, ['a.xml', 'b.xml'])
    assert recipe['structural_recipe_validated']
    return root, inventory, report, catalog, recipe


def test_saved_recipe_reopen_edit_and_immutable_history(tmp_path):
    root, inventory, report, catalog, recipe = collection(tmp_path)
    saved = save_xml_recipe_snapshot(tmp_path, recipe)
    path = tmp_path / saved['relative_path']; original = path.read_bytes()
    # Unrelated XML added later is not part of the original selected source set.
    (root / 'unrelated.xml').write_text('<different><x>0</x></different>')
    reopened, draft = reopen_xml_recipe(tmp_path, snapshot_id=saved['snapshot_id'])
    assert draft == recipe and reopened['source_fingerprints'] == catalog['source_fingerprints']
    _, pasted = reopen_xml_recipe(tmp_path, recipe=json.loads(json.dumps(recipe)))
    assert pasted == recipe
    # Remove all repeated fields. Inspecting branches removes obsolete rules,
    # but the strict API still reports them if not explicitly pruned.
    fields = [f['field_id'] for f in catalog['fields'] if f['kind'] == 'attribute']
    args = (inventory, report, ['a.xml', 'b.xml'], recipe['record_root_canonical_path'], fields)
    assert not build_xml_collection_recipe(*args, acknowledge_variants=True, rules=recipe['rules'])['structural_recipe_validated']
    edited = build_xml_collection_recipe(*args, acknowledge_variants=True, rules=recipe['rules'], prune_unused_rules=True)
    assert edited['structural_recipe_validated'] and not edited['rules']
    assert any('Removed obsolete rule' in warning for warning in edited['warnings'])
    second = save_xml_recipe_snapshot(tmp_path, edited)
    assert second['snapshot_id'] != saved['snapshot_id']
    assert read_xml_recipe_snapshot(tmp_path, saved['snapshot_id'])['recipe'] == recipe
    assert path.read_bytes() == original
    assert rebuild_xml_recipe_catalog(tmp_path)['recipes'] == 2
    assert list_xml_recipes(tmp_path)['total'] == 2


@pytest.mark.parametrize('change', ['edit','remove','symlink'])
def test_reopen_refuses_changed_saved_sources(tmp_path, change):
    root, _, _, _, recipe = collection(tmp_path)
    saved = save_xml_recipe_snapshot(tmp_path, recipe)
    source = root / 'a.xml'
    if change == 'edit': source.write_text('<report site="changed"/>')
    else:
        source.unlink()
        if change == 'symlink': source.symlink_to(root / 'b.xml')
    with pytest.raises(ValueError, match='changed or unavailable'):
        reopen_xml_recipe(tmp_path, snapshot_id=saved['snapshot_id'])
    assert read_xml_recipe_snapshot(tmp_path, saved['snapshot_id'])['recipe'] == recipe


def test_snapshot_parent_symlink_rejected(tmp_path):
    _, _, _, _, recipe = collection(tmp_path)
    outside = tmp_path / 'elsewhere'; outside.mkdir()
    (tmp_path / 'artifacts').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        save_xml_recipe_snapshot(tmp_path, recipe)
    assert not list(outside.iterdir())


@pytest.mark.parametrize('suffix', ['csv','tsv'])
def test_explicit_header_interpretations_through_publication(tmp_path, suffix):
    pytest.importorskip('pah_shared')
    delimiter = ',' if suffix == 'csv' else '\t'
    path = tmp_path / f'times.{suffix}'
    path.write_text('\n'.join(delimiter.join(row) for row in [
        ('Start','End','State'), ('08:00','08:01','Idle'), ('08:15','08:17','Run')])+'\n')
    original = path.read_bytes()
    with_header = data.resolve_matrix_source(path, header_mode='present')
    without = data.resolve_matrix_source(path, header_mode='absent')
    assert [c['title'] for c in with_header['columns']] == ['Start','End','State']
    assert len(with_header['rows']) == 2 and len(without['rows']) == 3
    assert [c['title'] for c in without['columns']] == ['column_1','column_2','column_3']
    assert with_header['source']['revision'] != without['source']['revision']
    assert data.inspect_file(path, header_mode='present').row_count == 2
    assert data.inspect_file(path, header_mode='absent').row_count == 3
    # The short all-text clock dataset that motivated the override must also
    # produce the expected durations without treating its labels as a row.
    start, end, _ = [c['id'] for c in with_header['columns']]
    duration = dict(op='derive_duration', start_column=start, end_column=end,
                    column_id='elapsed', title='Duration', input_mode='time_of_day',
                    unit='seconds', negative_policy='missing')
    working = data.preview_owned_matrix(path, dict(source=with_header['source'],
        operations=[duration], page=0, page_size=50), header_mode='present')
    assert [r['values']['elapsed'] for r in working['rows']] == [60, 120]
    for mode, snapshot in [('present',with_header),('absent',without)]:
        profile = data.preview_owned_matrix(path, header_mode=mode)
        ids = [c['id'] for c in profile['columns']]
        request = dict(source=profile['source'], working_source=profile['working_source'], operations=[],
                       column_ids=ids[::-1], row_ids=None, format=suffix)
        other = 'present' if mode == 'absent' else 'absent'
        with pytest.raises(data.MatrixSourceChanged):
            data.finalize_owned_matrix(path, request, header_mode=other)
        exported = data.finalize_owned_matrix(path, request, header_mode=mode)
        result = data.register_owned_matrix(path, request, project_root=tmp_path, header_mode=mode)
        derived = Path(result['path'])
        assert derived.read_bytes() == exported['text'].encode('utf-8')
        assert data.resolve_matrix_source(derived)['rows'] == snapshot['rows']
        event = data.load_provenance_event(derived)
        assert event['source']['rows'] == len(snapshot['rows'])
        assert event['source']['column_names'] == [c['title'] for c in snapshot['columns']]
        assert event['recipe']['snapshot']['header_mode'] == mode
        assert data.trace_lineage(derived)['root']['column_names'] == event['source']['column_names']
        with pytest.raises(data.MatrixSourceError, match='declared header'):
            data.resolve_matrix_source(derived, header_mode='absent')
    assert path.read_bytes() == original


def test_collection_header_cannot_be_reinterpreted(tmp_path):
    pytest.importorskip('pah_shared')
    _, _, _, _, recipe = collection(tmp_path)
    path = tmp_path / 'collection.csv'
    from ml_lab.data.xml_collection_export import materialize_xml_collection
    materialize_xml_collection(recipe, path, confirm=True)
    assert data.resolve_matrix_source(path, header_mode='present')['source']['has_header']
    with pytest.raises(data.MatrixSourceError, match='declared header'):
        data.resolve_matrix_source(path, header_mode='absent')


def test_recipe_editing_http(tmp_path):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    root, _, _, _, recipe = collection(tmp_path)
    saved = save_xml_recipe_snapshot(tmp_path, recipe)
    app = flask.Flask(__name__); app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='col02', experiment_project_root=tmp_path), url_prefix='/module')
    client = app.test_client(); url = '/module/data/xml/collection/recipe'
    response = client.post(url, data={'mode':'reopen','snapshot_id':saved['snapshot_id']})
    assert response.status_code == 200 and b'Save validated recipe snapshot' in response.data
    old_root = recipe['record_root_canonical_path']
    fields = recipe['selected_field_ids']
    form = {'directory':str(root),'recursive':'1','selected':['a.xml','b.xml'],
            'acknowledge_variants':'1','record_root':'/report/row','inspected_root':old_root,
            'field':fields,'mode':'validate'}
    response = client.post(url, data=form)
    assert response.status_code == 400 and b'Record root changed' in response.data
    form['mode'] = 'fields'
    response = client.post(url, data=form)
    assert response.status_code == 200 and b'value="text:/report/row/x" checked' in response.data


def test_header_override_http(tmp_path):
    import re
    flask = pytest.importorskip('flask')
    pytest.importorskip('pah_shared')
    from ml_lab.ui import create_ui_blueprint
    path = tmp_path / 'times.csv'
    path.write_text('Start,End,State\n08:00,08:01,Idle\n08:15,08:17,Run\n')
    app = flask.Flask(__name__); app.config['TESTING'] = True
    app.register_blueprint(create_ui_blueprint(name='col02', experiment_project_root=tmp_path,
                                                derived_output_root=tmp_path/'analysis/data/derived'), url_prefix='/module')
    client = app.test_client()
    discovered = client.post('/module/data', data={'paths':str(path)}).get_data(as_text=True)
    url = re.search(r'href="([^\"]+/data/source/[^\"/]+)"', discovered).group(1) + '/matrix'
    page = client.get(url+'?header_mode=present')
    assert page.status_code == 200 and b'First row is a header' in page.data
    assert b'header_mode=present' in page.data
    preview = client.get(url+'/workbench?header_mode=present').get_json()
    assert preview['source']['has_header']
    req = dict(source=preview['source'], working_source=preview['working_source'], operations=[],
               column_ids=[c['id'] for c in preview['columns']], row_ids=None, format='csv')
    assert client.post(url+'/finalize?header_mode=absent', json=req).status_code == 409
    response = client.post(url+'/register?header_mode=present', json=req)
    assert response.status_code == 201 and response.get_json()['rows'] == 2
