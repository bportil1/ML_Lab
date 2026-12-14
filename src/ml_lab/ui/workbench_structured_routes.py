"""Instance-scoped, mount-aware structured-uncertainty UI.

Project-local generation-pinned view; no source data in cookies, no automatic
inference/training. Uses the existing experiment store.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from flask import Blueprint, jsonify, request, render_template, url_for
from ml_lab.experiments import ExperimentStore
from .active_logical_dataset import (load_view, save_view, resolve_active_source,
    view_binding, require_view_binding, StructuredViewConflict)
from ml_lab import __version__
from ml_lab.structured import StructuredContractError
from .structured_workbench import LOCAL_FILE_KINDS, read_source, analyze, _strict_json, selection_fields, model_query_ids
from .structured_source_intake import browse_project_files
from .internal_artifact_selection import INTERNAL_XML_KIND, read_internal_xml, enforce_verified_mappings, enforce_verified_binding_plan
from .structured_graph_view import make_shared_graph_payload
from .structured_hia_view import hierarchy_overview, inspect_workspace_scope
from .contextual_hia import contextual_analysis
from .structured_sandbox import analyze_sandbox
from .structured_network_view import association_view
from ml_lab.structured import analyze_observed_network
from ml_lab.structured import source_sha256, atomic_node_statistics, analyze_neighbor_relationships, analyze_hierarchical_branch, analyze_hierarchical_level, analyze_hierarchical_conditional_level, analyze_hierarchical_factorized_level, analyze_hierarchical_network_accounting

def _shared_graph_available() -> bool:
    """Older PAH_Shared installations simply do not offer the opt-in view."""
    try:
        from importlib.resources import files
        root = files('pah_shared').joinpath('static')
        return all(root.joinpath(name).is_file() for name in
                   ('interactive_graph_view.mjs', 'interactive_graph_view.css'))
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        return False


def _shared_graph_asset_revision(asset: str = "interactive_graph_view.mjs") -> str | None:
    """Fingerprint the *installed* PAH_Shared renderer used by this process.

    A fixed /pah-shared URL previously allowed Firefox's cached ES module to
    survive a same-version package refresh. Version the import by real bytes,
    not by a package version or Git revision from another environment.
    """
    try:
        from importlib.resources import files
        root = files('pah_shared').joinpath('static')
        content = root.joinpath(asset).read_bytes()
        return hashlib.sha256(content).hexdigest()[:20]
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        return None


def _structured_controller_revision() -> str:
    """Invalidate local script caching when any graph controller changes."""
    base = Path(__file__).resolve().parent / 'static'
    digest = hashlib.sha256()
    for name in ('ml_lab_structured_graph.js', 'ml_lab_hia_workspace.js',
                 'ml_lab_hia_context.js', 'ml_lab_hia_cross_population.js', 'ml_lab_hia_atomic.js', 'ml_lab_hia_neighbors.js', 'ml_lab_hia_branch.js', 'ml_lab_hia_level.js', 'ml_lab_hia_conditional.js', 'ml_lab_hia_factorization.js', 'ml_lab_hia_network.js', 'ml_lab_hia_visuals.mjs', 'ml_lab_hia_visuals.css', 'ml_lab_structured_sandbox.js', 'ml_lab_structured_network.js', 'ml_lab_structured_selectors.js'):
        digest.update(name.encode('utf-8'))
        digest.update(base.joinpath(name).read_bytes())
    return digest.hexdigest()[:20]


SECTIONS = (('data', 'Data'), ('profiling', 'Feature Profiling'),
            ('representation', 'Representation'), ('comparison', 'Comparison'),
            ('tools', 'General ML Tools'))


def install_structured_routes(blueprint: Blueprint, *, name: str, project_root: Path):
    def current_context():
        store = ExperimentStore(project_root)
        return store, blueprint.ml_lab_workbench_reader(store)

    def current_selection():
        store, context = current_context()
        view = load_view(store, context)
        expected = request.args.get('source_revision')
        if expected is not None and not expected.startswith('sha256:'):
            raise StructuredViewConflict('Invalid source revision; reopen Structural Uncertainty.')
        binding = require_view_binding(context, view, binding=request.args.get('view_binding'),
            revision=expected[7:] if expected is not None else None,
            generation=request.args.get('generation'))
        return {**view['selection'], 'instance_id': context['instance_id'],
                'generation': context['generation'], 'view_binding': binding}

    def ensure_current_selection(selection):
        if current_selection() != selection:
            raise StructuredViewConflict('Selection changed during analysis; reopen the source.')

    def revalidate_selection(selection):
        # The browser can switch populations or datasets while an estimator runs.
        # Never publish or return an old report as the new selection's result.
        ensure_current_selection(selection)
        try:
            read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            raise StructuredViewConflict('Source changed during verification; reopen the source.') from exc
        ensure_current_selection(selection)

    def analysis_response(source, metadata, data, report, revision, *, selection, context=None):
        revalidate_selection(selection)
        payload = {'source_revision': revision, 'report': report}
        if context is not None:
            payload['context'] = context
        if report is not None and request.headers.get('X-ML-Lab-Publish') == 'explicit-analysis-publication':
            from ml_lab.artifacts.analysis_publication import publish_analysis
            try:
                payload['publication'] = publish_analysis(project_root, source=source,
                    metadata=metadata, configuration=data, report=report)
            except (ValueError, OSError, TypeError, KeyError, RecursionError) as exc:
                payload['publication_error'] = str(exc)
        return jsonify(payload)

    @blueprint.get('/workbench/structured/graph')
    def workbench_structured_graph():
        """Explicit read-only source view; fresh SHA-verified selection every call."""
        try:
            selection = current_selection()
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            payload = make_shared_graph_payload(source, fingerprint=selection['sha256'], metadata=metadata)
            payload['binding_contract'] = {
                'schema': 'ml-lab.observation-binding-plan@1',
                'source_digest': source_sha256(source),
                'observation_unit': source.observation_unit,
                'observed_columns': sorted(source.observations[0]['values']) if source.observations else [],
            }
            if 'verified_mappings' in metadata:
                payload['binding_contract']['verified_mappings'] = metadata['verified_mappings']
                payload['binding_contract']['mapping_origin'] = metadata.get('mapping_origin', 'verified_xml_lineage')
            if 'populations' in metadata:
                payload['population_context'] = {'selected':metadata['population_id'], 'populations':metadata['populations'], 'dataset_digest':metadata['dataset_digest']}
            ensure_current_selection(selection)
            return jsonify(payload)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.get('/workbench/structured/hierarchy')
    def workbench_structured_hierarchy():
        """HIA-03 level inventory from a freshly verified project-local source."""
        try:
            selection = current_selection()
            source, _ = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            report = hierarchy_overview(source, source_revision='sha256:' + selection['sha256'])
            ensure_current_selection(selection)
            return jsonify(report)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/inspect')
    def workbench_structured_hierarchy_inspect():
        """Explicit SHA-verified structural selection; no writes or estimators."""
        if not request.is_json or request.headers.get('X-ML-Lab-HIA') != 'explicit-inspection':
            return jsonify({'error': 'explicit same-origin JSON inspection required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            if not isinstance(data, dict) or set(data) != {'source_revision', 'scope', 'offset'}:
                raise StructuredContractError('HIA request requires source_revision, scope, offset')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, _ = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            report = inspect_workspace_scope(source, source_revision=revision,
                                             scope_input=data['scope'], offset=data['offset'])
            ensure_current_selection(selection)
            return jsonify(report)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/contextual')
    def workbench_structured_hierarchy_contextual():
        """Explicit contextual analysis; all bindings resolved on the server."""
        if not request.is_json or request.headers.get('X-ML-Lab-HIA') != 'explicit-contextual-analysis':
            return jsonify({'error': 'explicit same-origin contextual analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            if not isinstance(data, dict) or set(data) != {'source_revision', 'node_id', 'scope', 'min_samples'}:
                raise StructuredContractError('invalid contextual analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            result = contextual_analysis(source, metadata, node_id=data['node_id'],
                                         scope=data['scope'], min_samples=data['min_samples'])
            # Persist the existing estimator report schema, with exact resolved
            # mapping and scope evidence in the analysis configuration.
            configuration = {**data, 'context': result['context']}
            return analysis_response(source, metadata, configuration, result['report'],
                                     revision, selection=selection, context=result['context'])
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/cross-population')
    def workbench_structured_hierarchy_cross_population():
        """Read-only explicit analysis of one verified relational dataset."""
        if not request.is_json or request.headers.get('X-ML-Lab-HIA') != 'explicit-cross-population':
            return jsonify({'error': 'explicit same-origin cross-population analysis required'}), 400
        try:
            from ml_lab.structured import analyze_cross_population
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            fields = {'source_revision', 'dataset_digest', 'ancestor', 'descendant', 'mode',
                      'weighting', 'left', 'right', 'conditioning', 'min_samples'}
            if not isinstance(data, dict) or set(data) != fields:
                raise StructuredContractError('Invalid cross-population analysis request fields.')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('Source revision changed; reopen Structural Uncertainty.')
            source, metadata = read_source(project_root, selection['path'], selection['kind'],
                                           selection['sha256'], include_dataset=True)
            dataset = metadata.pop('_hierarchical_dataset', None)
            if dataset is None or data['dataset_digest'] != metadata.get('dataset_digest'):
                raise StructuredContractError('A current verified relational dataset is required.')
            config = {k: v for k,v in data.items() if k not in ('source_revision','dataset_digest')}
            report = analyze_cross_population(dataset, **config)
            # Recheck generation/revision after computation. No persistent
            # publication is attempted using the single-population HIA schema.
            revalidate_selection(selection)
            return jsonify({'source_revision': revision, 'source_digest': source_sha256(source),
                            'source_path': metadata['path'], 'configuration': data, 'report': report})
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/atomic')
    def workbench_structured_hierarchy_atomic():
        """Opt-in node-to-column SU-05 binding; source-pinned, read-only stats."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-atomic-statistics'):
            return jsonify({'error': 'explicit same-origin atomic analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'node_id', 'variable_id',
                        'occurrence_policy', 'bins', 'min_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA atomic statistics request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            output = atomic_node_statistics(source, node_id=data['node_id'],
                        variable_id=data['variable_id'], occurrence_policy=data['occurrence_policy'],
                        bins=data['bins'], min_samples=data['min_samples'])
            return analysis_response(source, metadata, data, output, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/neighbors')
    def workbench_structured_hierarchy_neighbors():
        """Explicit source-pinned, read-only HIA-05 neighbor estimation."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-neighbor-statistics'):
            return jsonify({'error': 'explicit same-origin neighbor analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'node_id', 'variable_id', 'neighbors',
                        'conditioning', 'occurrence_policy', 'bins',
                        'min_samples', 'min_stratum_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA neighbor analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            output = analyze_neighbor_relationships(
                source, node_id=data['node_id'], variable_id=data['variable_id'],
                neighbors=data['neighbors'], conditioning=data['conditioning'],
                occurrence_policy=data['occurrence_policy'], bins=data['bins'],
                min_samples=data['min_samples'], min_stratum_samples=data['min_stratum_samples'],
            )
            return analysis_response(source, metadata, data, output, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/branch-information')
    def workbench_structured_hierarchy_branch_information():
        """Explicit SHA-pinned branch-level estimates, read-only and opt-in."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-branch-information'):
            return jsonify({'error': 'explicit same-origin branch analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'branch_root_id', 'mappings', 'context',
                        'occurrence_policy', 'bins', 'min_samples', 'min_stratum_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA branch analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            report = analyze_hierarchical_branch(
                source, branch_root_id=data['branch_root_id'], mappings=data['mappings'],
                context=data['context'], occurrence_policy=data['occurrence_policy'],
                bins=data['bins'], min_samples=data['min_samples'],
                min_stratum_samples=data['min_stratum_samples'],
            )
            return analysis_response(source, metadata, data, report, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/level-information')
    def workbench_structured_hierarchy_level_information():
        """Explicit, source-revision-pinned empirical information for one level."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-level-information'):
            return jsonify({'error': 'explicit same-origin level analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'level', 'mappings', 'occurrence_policy',
                        'bins', 'min_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA level analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            report = analyze_hierarchical_level(
                source, level=data['level'], mappings=data['mappings'],
                occurrence_policy=data['occurrence_policy'], bins=data['bins'],
                min_samples=data['min_samples'],
            )
            return analysis_response(source, metadata, data, report, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/conditional-information')
    def workbench_structured_hierarchy_conditional_information():
        """Explicit HIA-08 empirical conditioning on mapped preceding levels."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-conditional-level-information'):
            return jsonify({'error': 'explicit same-origin conditional-level analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'level', 'mappings', 'preceding_mappings',
                        'target', 'occurrence_policy', 'bins', 'min_samples',
                        'min_stratum_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA conditional analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            report = analyze_hierarchical_conditional_level(
                source, level=data['level'], mappings=data['mappings'],
                preceding_mappings=data['preceding_mappings'], target=data['target'],
                occurrence_policy=data['occurrence_policy'], bins=data['bins'],
                min_samples=data['min_samples'], min_stratum_samples=data['min_stratum_samples'],
            )
            return analysis_response(source, metadata, data, report, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/factorized-information')
    def workbench_structured_hierarchy_factorized_information():
        """HIA-09 opt-in in-sample conditional independence model comparison."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-conditional-factorization'):
            return jsonify({'error': 'explicit same-origin factorization consent required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'level', 'mappings', 'preceding_mappings',
                        'target', 'occurrence_policy', 'bins', 'min_samples',
                        'min_stratum_samples', 'assumption_confirmed',
                        'factorization_mode', 'parent_sets'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA factorization analysis request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            report = analyze_hierarchical_factorized_level(
                source, level=data['level'], mappings=data['mappings'],
                preceding_mappings=data['preceding_mappings'], target=data['target'],
                assumption_confirmed=data['assumption_confirmed'],
                factorization_mode=data['factorization_mode'], parent_sets=data['parent_sets'],
                occurrence_policy=data['occurrence_policy'], bins=data['bins'],
                min_samples=data['min_samples'], min_stratum_samples=data['min_stratum_samples'],
            )
            return analysis_response(source, metadata, data, report, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/hierarchy/network-accounting')
    def workbench_structured_hierarchy_network_accounting():
        """Explicit matched-cohort network accounting; no automatic analysis."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-HIA') != 'explicit-network-information-accounting'):
            return jsonify({'error': 'explicit same-origin whole-network analysis required'}), 400
        try:
            selection = current_selection()
            data = _strict_json(request.get_data(as_text=True))
            required = {'source_revision', 'mappings', 'target', 'occurrence_policy',
                        'bins', 'min_samples'}
            if not isinstance(data, dict) or set(data) != required:
                raise StructuredContractError('invalid HIA network accounting request fields')
            revision = 'sha256:' + selection['sha256']
            if data['source_revision'] != revision:
                raise StructuredContractError('HIA source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            enforce_verified_mappings(metadata, data)
            report = analyze_hierarchical_network_accounting(
                source, mappings=data['mappings'], target=data['target'],
                occurrence_policy=data['occurrence_policy'], bins=data['bins'],
                min_samples=data['min_samples'],
            )
            return analysis_response(source, metadata, data, report, revision, selection=selection)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/sandbox')
    def workbench_structured_sandbox():
        """Explicit analysis only; same origin, read-only, SHA-pinned per request."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-Sandbox') != 'explicit-analysis'):
            return jsonify({'error': 'explicit same-origin JSON analysis request required'}), 400
        try:
            selection = current_selection()
            source, metadata = read_source(project_root, selection['path'], selection['kind'], selection['sha256'])
            payload = _strict_json(request.get_data(as_text=True))
            if not isinstance(payload, dict):
                raise StructuredContractError('sandbox request must be a JSON object')
            enforce_verified_binding_plan(metadata, payload.get('binding_plan'))
            report = analyze_sandbox(source, source_revision='sha256:' + selection['sha256'],
                                     request_data=payload)
            revalidate_selection(selection)
            return jsonify(report)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.post('/workbench/structured/network')
    def workbench_structured_network():
        """Explicit, SHA-pinned all-variable empirical analysis; optional explicit publication; no job."""
        if (not request.is_json or
                request.headers.get('X-ML-Lab-Network') != 'explicit-analysis'):
            return jsonify({'error': 'explicit same-origin JSON network request required'}), 400
        try:
            publish = request.headers.get('X-ML-Lab-Publish') == 'explicit-analysis-publication'
            if publish and not request.args.get('view_binding'):
                raise StructuredViewConflict('Publishing requires an exact source selection; reopen Structural Uncertainty.')
            selection = current_selection()
            payload = _strict_json(request.get_data(as_text=True))
            allowed = {'source_revision', 'variables', 'conditioning', 'bins',
                       'missing_policy', 'min_samples', 'min_stratum_samples'}
            if not isinstance(payload, dict) or set(payload) - allowed:
                raise StructuredContractError('unsupported network analysis request fields')
            source_revision = 'sha256:' + selection['sha256']
            if payload.get('source_revision') != source_revision:
                raise StructuredContractError('source revision mismatch: reopen the source')
            source, metadata = read_source(project_root, selection['path'],
                                    selection['kind'], selection['sha256'])
            report = analyze_observed_network(
                source, variables=tuple(payload.get('variables', []))
                  if isinstance(payload.get('variables', []), list) else payload.get('variables'),
                conditioning=tuple(payload.get('conditioning', []))
                  if isinstance(payload.get('conditioning', []), list) else payload.get('conditioning'),
                bins=payload.get('bins', {}),
                missing_policy=payload.get('missing_policy', 'complete_case'),
                min_samples=payload.get('min_samples', 5),
                min_stratum_samples=payload.get('min_stratum_samples', 2),
            )
            view = association_view(report, source_revision=source_revision)
            revalidate_selection(selection)
            response = {'source_revision': source_revision, 'report': report, 'view': view}
            if publish:
                from ml_lab.artifacts.analysis_publication import publish_information_analysis
                configuration = {'source_revision': source_revision,
                    'variables': report['variables'], 'conditioning': report['conditioning'],
                    'bins': payload.get('bins') or {}, **{key: report['estimator'][key] for key in
                        ('missing_policy', 'min_samples', 'min_stratum_samples')}}
                try:
                    published = publish_information_analysis(project_root, source=source,
                        metadata=metadata, configuration=configuration, report=report)
                    response['publication'] = published
                    descriptor = published['descriptor']
                    response['publication_url'] = url_for(request.blueprint + '.workbench_artifacts',
                        primary_path=descriptor['primary_path'], artifact_id=descriptor['artifact_id'])
                except (ValueError, OSError, TypeError, KeyError, RecursionError) as exc:
                    response['publication_error'] = str(exc)
            return jsonify(response)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            return jsonify({'error': str(exc)}), 409

    @blueprint.route('/workbench/structured', methods=['GET', 'POST'])
    def workbench_structured():
        submitted = request.form if request.method == 'POST' else request.args
        section = submitted.get('section', 'data')
        if section not in dict(SECTIONS):
            return jsonify({'error': 'invalid workbench section'}), 400
        action = (request.form.get('action', '') if request.method == 'POST'
                  else 'follow_active' if request.args.get('use_active') == '1' else '')
        source = report = artifact = metadata = selection = None
        error, model_text, status = None, '', 200
        discovered = ()
        mode = None
        context = None
        binding = None
        focus_node = None
        try:
            store, context = current_context()
            view = load_view(store, context)
            if action == 'browse' or request.args.get('browse') == '1':
                discovered = browse_project_files(project_root)
            if action == 'clear':
                if request.form.get('view_binding') is not None:
                    require_view_binding(context, view, binding=request.form['view_binding'])
                save_view(store, context, 'cleared', None, expected_view=view)
                mode = 'cleared'
            else:
                if action == 'select_internal':
                    identity = request.form.get('artifact_id')
                    if not identity:
                        raise StructuredContractError('Select an identified publication from the artifact browser.')
                    source, metadata = read_internal_xml(project_root, request.form.get('path', ''), artifact_id=identity)
                    mode = 'manual'
                elif action == 'select':
                    if request.form.get('kind') == INTERNAL_XML_KIND:
                        raise StructuredContractError('Use the internal artifact browser to open a verified publication.')
                    kind = request.form.get('kind', 'auto')
                    if kind == 'custom_paths':
                        kind = 'paths:' + request.form.get('path_separator', '')
                    source, metadata = read_source(project_root, request.form.get('path', ''), kind)
                    mode = 'manual'
                elif action == 'select_population':
                    from .relational_source import INTERNAL_KIND, EXTERNAL_KIND
                    require_view_binding(context, view, binding=request.form.get('view_binding'),
                        revision=request.form.get('view_revision', ''),
                        generation=request.form.get('view_generation', ''))
                    previous = view['selection']
                    _, previous_meta = read_source(project_root, previous['path'], previous['kind'], previous['sha256'])
                    pid = request.form.get('population_id')
                    if pid not in {p['id'] for p in previous_meta.get('populations', [])}:
                        raise StructuredContractError('Unknown observation population.')
                    prefix = INTERNAL_KIND if previous_meta.get('internal_publication') else EXTERNAL_KIND
                    source, metadata = read_source(project_root, previous['path'], prefix + pid)
                    if metadata['dataset_digest'] != previous_meta['dataset_digest']:
                        raise StructuredContractError('Relational dataset changed; reopen it.')
                    # Focus is presentation-only and must name an original node
                    # in the newly verified population graph. Never carry a
                    # display summary or arbitrary client ID into an estimator.
                    requested_focus = request.form.get('focus_node')
                    if requested_focus and any(n['id'] == requested_focus for n in source.nodes):
                        focus_node = requested_focus
                    mode = view['mode']
                elif action == 'follow_active' or (view is None and action in ('', 'browse')):
                    source, metadata = resolve_active_source(project_root, context)
                    mode = 'active'
                elif view is not None:
                    mode = view['mode']
                    selection = view['selection']
                    if selection:
                        require_view_binding(context, view)
                        source, metadata = read_source(project_root, selection['path'],
                                                       selection['kind'], selection['sha256'])
                if metadata is not None:
                    selection = {key: metadata[key] for key in ('path', 'kind', 'sha256')}
                if action in ('select', 'select_internal', 'follow_active', 'select_population') or (view is None and mode == 'active'):
                    save_view(store, context, mode, selection, expected_view=view)
                    view = {'mode': mode, 'selection': selection}
                binding = view_binding(context, view)
                if action not in ('', 'select', 'select_internal', 'browse', 'clear', 'follow_active', 'select_population'):
                    if source is None:
                        raise StructuredContractError('Dataset selection changed; reopen Structural Uncertainty.')
                    expected = request.form.get('view_revision')
                    expected_generation = request.form.get('view_generation')
                    if ((mode == 'active' or expected is not None) and expected != selection['sha256']
                            or (mode == 'active' or expected_generation is not None) and expected_generation != str(context['generation'])):
                        raise StructuredViewConflict('Source revision changed; reopen Structural Uncertainty.')
                    require_view_binding(context, view, binding=request.form.get('view_binding'))
                    report, artifact = analyze(source, section, action, request.form)
                    revalidate_selection({**selection, 'instance_id': context['instance_id'],
                                          'generation': context['generation'], 'view_binding': binding})
                    if request.form.get('download') in ('report', 'artifact'):
                        output = artifact if request.form['download'] == 'artifact' and artifact is not None else report
                        response = jsonify(output)
                        response.headers['Content-Disposition'] = 'attachment; filename="structured-analysis.json"'
                        return response
                    if action in ('draft', 'fit'):
                        model_text = json.dumps(artifact, indent=2, ensure_ascii=False)
        except (StructuredContractError, ValueError, TypeError, OSError, RecursionError) as exc:
            error, status = str(exc), 400
            report = artifact = None
            # Failed selection transitions must never display uncommitted sources.
            # Ordinary estimator validation errors retain the verified controls.
            if (binding is None or isinstance(exc, StructuredViewConflict) or
                    'changed' in error or 'invalid selection' in error):
                source, metadata, binding = None, None, None
        if not model_text and request.method == 'POST':
            model_text = request.form.get('model_json', '')
        chart = []
        if isinstance(report, dict) and isinstance(report.get('candidates'), list):
            for item in report['candidates']:
                retention = item['retention']
                chart.append({'label': item['label'],
                              'nodes': round(retention['node_identity_fraction'] * 100, 1),
                              'edges': (round(retention['edge_identity_fraction'] * 100, 1)
                                        if retention['edge_identity_fraction'] is not None else None),
                              'loss': item['predictive_holdout']['holdout_log_loss_nats'],
                              'status': item['predictive_holdout']['status']})
        return render_template('ml_lab_ui/workbench_structured.html', version=__version__,
                               section=section, sections=SECTIONS, selection=selection,
                               active_context=context, view_mode=mode, view_binding=binding,
                               source=metadata, focus_node=focus_node if metadata is not None else None, kinds=LOCAL_FILE_KINDS, discovered=discovered, report=report, chart=chart,
                               report_json=(json.dumps(report, indent=2, ensure_ascii=False)
                                            if report is not None else ''),
                               error=error, values=submitted, model_text=model_text,
                               selected_fields=selection_fields(submitted),
                               selector_nodes=[n['id'] for n in source.nodes] if source is not None else [],
                               model_query_ids=model_query_ids(model_text),
                               shared_graph_available=_shared_graph_available(),
                               shared_graph_revision=_shared_graph_asset_revision(),
                               shared_matrix_revision=_shared_graph_asset_revision("readonly_matrix.mjs"),
                               graph_controller_revision=_structured_controller_revision()), status
