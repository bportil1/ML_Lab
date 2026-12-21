"""ML-UW-04: feature exploration for a verified active workbench dataset.

No changes to the legacy UI blueprint or its profiling routes. The new path
works in standalone Flask and any PAH-mounted Blueprint with a project root.
"""
from __future__ import annotations

from pathlib import Path

from flask import Blueprint, jsonify, redirect, render_template, request, url_for

from ml_lab import __version__


def install_feature_routes(blueprint: Blueprint, *, project_root: Path, workbench_context) -> None:
    from ml_lab.experiments import ExperimentStore
    from ml_lab.experiments.datasets import _project_file
    from ml_lab.experiments.feature_roles import feature_roles, set_feature_role
    from ml_lab.experiments.workbench import get_workbench_instance
    from ml_lab.experiments.workbench import WorkbenchConflict, WorkbenchInstanceError
    from ml_lab.data.feature_explorer import explore_features, explore_cached_views
    from ml_lab.data.feature_dependency import dependency_matrix, METRIC_LABELS
    from ml_lab.experiments.feature_profile_cache import (
        feature_report_key, feature_baseline_key, load_feature_report, save_feature_report,
    )

    def build_report(store, context, *, include_matrix=True, values=None, allow_legacy_limit=False):
        values = request.values if values is None else values
        if context['status'] != 'ready':
            raise WorkbenchInstanceError('Select or repair a dataset in Data before profiling')
        selected = context['active_dataset']
        source, _ = _project_file(store, selected['path'])
        overrides = feature_roles(store, context)
        names = selected['column_names']
        choice = values.get('selected')
        left = values.get('left')
        right = values.get('right')
        choice = choice if choice in names else None
        left = left if left in names else None
        right = right if right in names and right != left else None
        metric = values.get('metric', 'normalized_mutual_information')
        if metric not in METRIC_LABELS:
            raise ValueError('Unknown dependency metric')
        try:
            raw_limit = values.get('matrix_limit', '')
            limit = None if raw_limit in ('', 'None', 'all') else int(raw_limit)
        except ValueError as exc:
            raise ValueError('Invalid matrix size') from exc
        if limit is not None and limit < 1:
            raise ValueError('Matrix size must be a positive integer or blank')
        if not allow_legacy_limit:
            limit = None
        key = feature_report_key(context, selected=choice, left=left, right=right, overrides=overrides)
        refreshed = values.get('refresh') == '1'
        baseline_key = feature_baseline_key(context, overrides=overrides)
        report = None if refreshed else load_feature_report(store, context, key)
        cache_status = 'hit' if report is not None else 'computed'
        if report is None:
            # Reuse the scientific baseline; each new view reads verified
            # source observations without rerunning A2 relationships.
            baseline = None if refreshed else load_feature_report(store, context, baseline_key)
            if baseline is not None and isinstance(baseline.get('columns'), list):
                report = explore_cached_views(
                    str(source), source_sha256=selected['sha256'], baseline=baseline,
                    selected=choice, left=left, right=right,
                )
                cache_status = 'reused'
            else:
                report = explore_features(
                    str(source), source_sha256=selected['sha256'], overrides=overrides,
                    selected=choice, left=left, right=right,
                )
            # Hash/provenance verification before cache access and again after
            # computation: never store a snapshot of changing source bytes.
            confirmed = get_workbench_instance(store, context['instance_id'])
            if (confirmed['status'] != 'ready'
                    or confirmed['generation'] != context['generation']
                    or confirmed['experiment_id'] != context['experiment_id']
                    or confirmed['experiment_revision'] != context['experiment_revision']
                    or confirmed['active_dataset']['sha256'] != selected['sha256']
                    or confirmed['active_dataset']['path'] != selected['path']):
                raise WorkbenchConflict('Dataset or workbench changed during profiling; reload')
            stored = save_feature_report(
                store, context, key, report, preserve_cache_key=baseline_key,
            )
            # Only record a new baseline when this request actually computed
            # the full A2 profile. An explicit refresh rebuilds it.
            if cache_status == 'computed':
                save_feature_report(
                    store, context, baseline_key, report, preserve_cache_key=baseline_key,
                )
        else:
            stored = True
        # Even a cache hit must still refer to the active revision.
        confirmed = get_workbench_instance(store, context['instance_id'])
        if (confirmed['status'] != 'ready' or confirmed['generation'] != context['generation']
                or confirmed['experiment_id'] != context['experiment_id']
                or confirmed['experiment_revision'] != context['experiment_revision']
                or confirmed['active_dataset']['sha256'] != selected['sha256']
                or confirmed['active_dataset']['path'] != selected['path']
                or feature_roles(store, confirmed) != overrides):
            raise WorkbenchConflict('Dataset or workbench changed during profiling; reload')
        if include_matrix:
            report['matrix'] = dependency_matrix(
                report['relationships'], report['columns'], metric=metric, limit=limit,
            )
        report['cache'] = {'status': cache_status, 'stored': stored}
        report['profile_key'] = baseline_key
        return report

    @blueprint.get('/workbench/feature-profiling')
    def workbench_feature_profiling():
        context = workbench_context()
        report = None
        error = None
        if context['status'] == 'ready' and request.args.get('inspect') == '1':
            try:
                report = build_report(ExperimentStore(project_root), context, include_matrix=False)
            except (OSError, ValueError) as exc:
                error = str(exc)
        from .feature_hierarchy import column_hierarchy
        hierarchy = column_hierarchy([c['name'] for c in report['columns'] if c['role'] != 'exclude']) if report else None
        return render_template(
            'ml_lab_ui/workbench_feature_profiling.html', version=__version__,
            context=context, report=report, error=error, column_tree=hierarchy,
        ), (409 if error else 200)

    def verify_inspection_pin(store, context, payload):
        if (context['status'] != 'ready'
                or payload.get('instance_id') != context['instance_id']
                or payload.get('generation') != str(context['generation'])
                or payload.get('revision') != str(context['experiment_revision'])
                or payload.get('source_sha256') != context['active_dataset']['sha256']
                or payload.get('profile_key') != feature_baseline_key(
                    context, overrides=feature_roles(store, context))):
            raise WorkbenchConflict('Active dataset or display roles changed; reopen Feature Profiling')
        names = context['active_dataset']['column_names']
        for key in ('selected', 'left', 'right'):
            if payload.get(key) is not None and (not isinstance(payload[key], str) or payload[key] not in names):
                raise ValueError('Unknown feature in inspection request')
        if payload.get('left') is not None and payload.get('left') == payload.get('right'):
            raise ValueError('Relationship inspection requires two distinct features')

    @blueprint.route('/workbench/feature-profiling/json', methods=['GET', 'POST'])
    def workbench_feature_profiling_json():
        context = workbench_context()
        store = ExperimentStore(project_root)
        try:
            if request.method == 'POST':
                payload = request.get_json(silent=True)
                if not isinstance(payload, dict):
                    raise ValueError('Expected a JSON export request')
                verify_inspection_pin(store, context, payload)
                metric = payload.get('metric', 'normalized_mutual_information')
                if not isinstance(metric, str) or metric not in METRIC_LABELS:
                    raise ValueError('Unknown dependency metric')
                values = {key: payload.get(key) for key in ('selected', 'left', 'right')}
                values['metric'] = metric
                report = build_report(store, context, values=values)
                if report['profile_key'] != payload['profile_key']:
                    raise WorkbenchConflict('Display roles changed; reopen Feature Profiling')
                return jsonify(report)
            # Preserve explicit legacy JSON limit requests; the workbench export
            # never supplies a limiting value.
            if 'profile_key' in request.args:
                verify_inspection_pin(store, context, request.args)
            report = build_report(store, context, allow_legacy_limit=True)
            if 'profile_key' in request.args and report['profile_key'] != request.args['profile_key']:
                raise WorkbenchConflict('Display roles changed; reopen Feature Profiling')
            return jsonify(report)
        except (OSError, ValueError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/feature-profiling/inspect')
    def workbench_feature_inspect():
        # Read-only inspection; POST avoids URI-length limits for canonical paths.
        # Do not loosen explicit host-wide request policies.
        context = workbench_context()
        store = ExperimentStore(project_root)
        try:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValueError('Expected a JSON inspection request')
            verify_inspection_pin(store, context, payload)
            matrix_only = payload.get('view') == 'matrix'
            values = {key: payload.get(key) for key in ('selected', 'left', 'right')}
            if matrix_only:
                metric = payload.get('metric')
                if not isinstance(metric, str) or metric not in METRIC_LABELS:
                    raise ValueError('Unknown dependency metric')
                values['metric'] = metric
            report = build_report(store, context, include_matrix=matrix_only, values=values)
            if report['profile_key'] != payload['profile_key']:
                raise WorkbenchConflict('Display roles changed; reopen Feature Profiling')
            if matrix_only:
                return jsonify(report['matrix'])
            return render_template('ml_lab_ui/_feature_inspection.html', report=report)
        except (OSError, ValueError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/feature-profiling/role')
    def workbench_feature_role():
        context = workbench_context()
        generation = request.form.get('expected_generation', '')
        try:
            if not generation.isdecimal():
                raise WorkbenchConflict('Invalid generation; reload feature profiling')
            set_feature_role(
                ExperimentStore(project_root), context['instance_id'],
                column=request.form.get('column', ''),
                role='exclude' if request.form.get('remove') == '1' else request.form.get('role', ''),
                source_sha256=request.form.get('source_sha256', ''),
                expected_generation=int(generation),
            )
        except (OSError, ValueError) as exc:
            return jsonify({'error': str(exc)}), 409 if isinstance(exc, WorkbenchConflict) else 400
        return redirect(url_for(request.blueprint + '.workbench_feature_profiling',
                                inspect='1'))
