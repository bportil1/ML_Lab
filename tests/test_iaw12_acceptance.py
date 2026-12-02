"""Offline lifecycle integration and scale-policy checks."""
import importlib.util
from pathlib import Path
from dataclasses import replace
import pytest

from ml_lab.structured import ComparisonCandidate, TransformationPlan, compare_representations
from test_ml_uw_35_representation_comparison import structured, study
from test_su09_structural_retention import dataset, study_for
from ml_lab.structured import compare_structural_retention


def test_synthetic_publication_lifecycle(tmp_path):
    spec = importlib.util.spec_from_file_location('iaw12_acceptance', Path(__file__).resolve().parents[1] / 'tools/iaw12_acceptance.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for sources, records in [(4, 1), (12, 20)]:
        result = module.run_workload(tmp_path / str(sources), sources=sources, records=records)
        assert result['main_rows'] == sources * records
        assert result['child_rows'] == 2 * sources * records
        assert result['source_preserved'] and result['publication_reopened']
        assert all(v >= 0 for v in result['stage_seconds'].values())


def test_comparison_candidates_and_budget_roundtrip():
    plan = study()
    extra = tuple(ComparisonCandidate(f'extra-{i}', TransformationPlan('flat'), ('x', 'z')) for i in range(13))
    plan = replace(plan, candidates=plan.candidates + extra)
    assert plan.max_joint_states is None
    assert type(plan).from_dict(plan.to_dict()) == plan
    report = compare_representations(structured(), plan)
    assert len(report['candidates']) == len(plan.candidates)


def test_retention_defaults_and_explicit_budget_roundtrip():
    source, binding = dataset()
    plan = study_for(source, binding)
    assert plan.max_joint_states is None
    assert type(plan).from_dict(plan.to_dict()) == plan
    assert len(compare_structural_retention(source, binding, plan).to_dict()['candidates']) == 4
    assert replace(plan, max_joint_states=100000).max_joint_states == 100000
    assert replace(plan, min_train_rows=50001).min_train_rows == 50001


def test_large_recipe_snapshot(tmp_path):
    from test_xml_recipe_catalog_p516 import fixture
    from ml_lab.data.xml_recipe_catalog import save_xml_recipe_snapshot, read_xml_recipe_snapshot
    root, _, digest, recipe = fixture(tmp_path)
    recipe['selected_sources'] = [{'relative_path': f'file{i}.xml', 'source_fingerprint': 'sha256:' + digest} for i in range(1001)]
    recipe['description'] = 'x' * (2 * 1024 * 1024)
    receipt = save_xml_recipe_snapshot(root, recipe)
    assert read_xml_recipe_snapshot(root, receipt['snapshot_id'])['recipe'] == recipe


def test_matrix_all_columns_and_explicit_display_selection():
    from itertools import combinations
    from ml_lab.data.feature_dependency import dependency_matrix
    columns = [{'name': f'v{i}'} for i in range(26)]
    relationships = [{'left': a['name'], 'right': b['name'], 'pearson': .5, 'pair_count': 3}
                     for a, b in combinations(columns, 2)]
    full = dependency_matrix(relationships, columns, metric='pearson')
    assert len(full['names']) == 26 and full['omitted_count'] == 0
    assert len(dependency_matrix(relationships, columns, metric='pearson', limit=23)['names']) == 23
