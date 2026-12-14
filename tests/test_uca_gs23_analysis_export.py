"""Consumer regression: actual GS-22 synthetic exports, no producer import."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd
import pytest

from ml_lab.structured import StructuredObject, StructuredContractError, describe_structure
from ml_lab.structured.adapters import AnalysisExport, cross_module_adapters
from ml_lab.cli import main

FIXTURES = Path(__file__).parent / 'fixtures' / 'analysis_export'


@pytest.mark.parametrize('language', ['python', 'atlas'])
def test_real_producer_fixture_and_native_graph(language):
    path = FIXTURES / (language + '.zip')
    package = AnalysisExport.load(path)
    assert package.archive_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as archive:
        group = json.loads(archive.read('snapshot.json'))
    graphs = {'system': group['system_graph'], **group['graphs']}
    assert set(package.lenses) == set(graphs)
    for lens, entry in graphs.items():
        obj = cross_module_adapters().adapt('analysis_export:' + lens, package).require_lossless()
        assert not obj.observations
        assert 'aligned_observations' not in obj.capabilities
        assert obj.provenance['snapshot_id'] == group['analysis_snapshot']['snapshot_id']
        assert obj.provenance['source_freshness_rechecked'] is False
        doc = obj.to_dict()
        for collection in ('nodes', 'edges'):
            assert [n['attributes']['original_record'] for n in doc[collection]] == entry['graph_view'][collection]
        assert describe_structure(obj)['support']['nodes'] == len(obj.nodes)
        assert StructuredObject.from_json(obj.to_json()).to_dict() == doc
    assert 'rooted_hierarchy' in package.graph('ast_graph_view').capabilities
    metrics = package.metric_frame()
    assert metrics.source_id.tolist() == [r['source_id'] for r in group['files']]
    assert str(metrics.diagnostic_count.dtype) == 'Int64'
    assert metrics.attrs['non_predictor_columns'] == ['source_id','language','file_status']
    if language == 'python':
        assert metrics.graph_view_nodes.isna().all()
    else:
        assert metrics.control_flow_view_nodes.isna().all()
        assert any(r['status'] == 'ambiguous' and len(r['targets']) == 2 for r in package.records('relationships.jsonl'))
        assert any(not r['targets'] for r in package.records('relationships.jsonl'))


def test_partial_opt_in_and_nulls():
    path = FIXTURES / 'partial.zip'
    with pytest.raises(StructuredContractError, match='explicit permission'):
        AnalysisExport.load(path)
    package = AnalysisExport.load(path, allow_historical=True)
    frame = package.metric_frame()
    assert frame.loc[frame.file_status == 'failed', frame.columns[3:]].isna().all().all()
    assert package.provenance()['complete'] is False


def rewrite(name, transform, *, rehash=False, extra=None):
    raw = (FIXTURES/'python.zip').read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as source:
        entries = {n:source.read(n) for n in source.namelist()}
    entries[name] = transform(entries[name])
    if rehash:
        manifest = json.loads(entries['manifest.json'])
        for e in manifest['entries']:
            if e['path'] == name:
                e.update(bytes=len(entries[name]), sha256=hashlib.sha256(entries[name]).hexdigest())
        entries['manifest.json'] = json.dumps(manifest).encode()
    target = io.BytesIO()
    with zipfile.ZipFile(target,'w') as archive:
        for n, data in entries.items():
            archive.writestr(n,data)
        if extra:
            archive.writestr(extra,b'not extracted')
    return target.getvalue()


@pytest.mark.parametrize('name,transform,rehash,match', [
    ('file_metrics.csv', lambda b:b+b'bad\n', False, 'checksum'),
    ('file_metrics.csv', lambda b:b.replace(b',python,',b',atlas,',1), True, 'CSV differs'),
    ('graph_nodes.jsonl', lambda b:b+b'null\n', True, 'table differs'),
    ('snapshot.json', lambda b:b.replace(b'"complete":true', b'"complete":false',1), True, 'seal'),
    ('metrics.json', lambda b:b.replace(b'"relationship_count":',b'"relationship_count":999',1), True, 'metrics'),
    ('manifest.json', lambda b:b.replace(b'"schema":', b'"schema":"bad","schema":',1),False,'duplicate JSON'),
])
def test_reject_invalid_packages(name,transform,rehash,match):
    with pytest.raises(StructuredContractError,match=match):
        AnalysisExport.load(rewrite(name,transform,rehash=rehash))


def test_no_path_extraction_and_no_overwrite(tmp_path):
    package = AnalysisExport.load(FIXTURES/'python.zip')
    with pytest.raises(StructuredContractError, match='ZIP member'):
        AnalysisExport.load(rewrite('manifest.json',lambda b:b,extra='../escape'))
    assert not (tmp_path.parent/'escape').exists()
    out = tmp_path/'new'
    receipt = package.export_to(out,lenses=['ast_graph_view'])
    assert set(receipt['graphs']) == {'ast_graph_view'}
    assert set(receipt['unselected_graph_lenses']) == set(package.lenses)-{'ast_graph_view'}
    for entry in receipt['files']:
        assert hashlib.sha256((out/entry['path']).read_bytes()).hexdigest() == entry['sha256']
    assert (out/'source-export.zip').read_bytes() == (FIXTURES/'python.zip').read_bytes()
    with pytest.raises(FileExistsError):
        package.export_to(out)


def test_existing_data_and_structure_intake(tmp_path):
    from ml_lab.data import read_dataset_frame
    from ml_lab.ui.structured_workbench import read_source
    out = tmp_path/'imported'
    assert main(['data','import-analysis',str(FIXTURES/'atlas.zip'),'--output',str(out)]) == 0
    assert main(['data','import-analysis',str(FIXTURES/'atlas.zip'),'--output',str(out)]) == 2
    frame = read_dataset_frame(out/'file_metrics.csv')
    assert len(frame) == 3 and frame.control_flow_view_nodes.isna().all()
    result = read_source(tmp_path,'imported/ast_graph_view.structured.json','auto')
    # Native UI intake returns the validated object and its source metadata.
    assert any(isinstance(item, StructuredObject) and 'rooted_hierarchy' in item.capabilities for item in result)
