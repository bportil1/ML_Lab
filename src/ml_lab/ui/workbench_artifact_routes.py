"""IAW-07: project-bound, read-only internal publication browser."""
from pathlib import Path

from flask import Blueprint, render_template, request, make_response, jsonify, url_for

from ml_lab.artifacts import (inspect_artifact_lifecycle, resolve_internal_artifact,
                              resolve_xml_collection_hia_bridge)


def install_artifact_routes(blueprint: Blueprint, *, project_root: Path) -> None:
    @blueprint.route('/api/workbench/file-context', methods=['GET', 'POST'])
    def workbench_file_context():
        from ml_lab.artifacts.workbench import state, update
        try:
            context = blueprint.ml_lab_workbench_reader()
            if request.method == 'POST':
                payload = request.get_json(silent=True)
                if not isinstance(payload, dict):
                    raise ValueError('Expected a JSON action.')
                result = update(project_root, context['instance_id'], payload.get('action'),
                                path=payload.get('path'), checkpoint_id=payload.get('checkpoint_id'),
                                label=payload.get('label'))
            else:
                result = state(project_root, context['instance_id'])
            result['root'] = str(project_root)
            result['active_path'] = (context.get('active_dataset') or {}).get('path')
            result['transform_url'] = url_for(request.blueprint + '.data_transform', workbench_input='1')
            response = jsonify(result)
            response.headers['Cache-Control'] = 'no-store'
            return response
        except (ValueError, OSError, TypeError) as exc:
            return jsonify({'error': str(exc)}), 400

    @blueprint.get('/workbench/artifacts')
    def workbench_artifacts():
        report = selected = structure = analysis = lifecycle = saved_network = test_checkpoint = None
        error = None
        status = 200
        path = request.args.get('primary_path')
        identity = request.args.get('artifact_id')
        inspect = request.args.get('inspect') == 'structure'
        try:
            if path is None and identity is None and not inspect:
                lifecycle = inspect_artifact_lifecycle(project_root)
                report = lifecycle["inventory"]
            else:
                explicit_collection = (request.args.get('lookup') == 'collection' and not inspect
                                       and path and path.endswith(('.csv.collection.json', '.tsv.collection.json')))
                if not path or (not identity and not explicit_collection):
                    raise ValueError('Select a publication from the artifact inventory or enter an exact collection manifest path.')
                item = resolve_internal_artifact(project_root, primary_path=path)
                if identity is not None and item.descriptor.artifact_id != identity:
                    raise ValueError('Publication identity changed; refresh the inventory.')
                selected = item.to_dict()
                if item.authority == 'structured_test_network' and item.verification.status == 'verified':
                    from ml_lab.artifacts.structured_test_checkpoints import inspect_test_checkpoint
                    checked, test_checkpoint = inspect_test_checkpoint(project_root, path)
                    if checked.descriptor.artifact_id != identity or checked.verification.status != 'verified':
                        raise ValueError('Checkpoint identity changed; refresh the inventory.')
                if item.authority == 'hia_analysis_publication' and item.verification.status == 'verified':
                    from ml_lab.artifacts.analysis_publication import inspect_analysis_publication
                    checked, doc, lineage = inspect_analysis_publication(project_root, path)
                    if checked.verification.status != 'verified' or checked.descriptor.artifact_id != identity:
                        raise ValueError('Analysis publication changed during inspection.')
                    if request.args.get('download') == 'publication':
                        response = jsonify(doc)
                        response.headers['Content-Disposition'] = 'attachment; filename="analysis-publication.json"'
                        response.headers['Cache-Control'] = 'no-store'
                        return response
                    analysis = {'source': doc['source'], 'configuration': doc['configuration'],
                                'software': doc['software'], 'report_schema': doc['report']['schema'],
                                'report': doc['report'],
                                'lineage': lineage}
                    from ml_lab.artifacts.analysis_publication import NETWORK_PUBLICATION_SCHEMA
                    if doc['schema'] == NETWORK_PUBLICATION_SCHEMA:
                        from .structured_network_view import association_view
                        saved_network = {'source_revision': doc['source']['revision'], 'report': doc['report'],
                            'view': association_view(doc['report'], source_revision=doc['source']['revision'])}
                if inspect:
                    if item.verification.status != 'verified' or item.descriptor.kind != 'xml_collection':
                        raise ValueError('Structure inspection requires a verified XML collection.')
                    view = resolve_xml_collection_hia_bridge(project_root, primary_path=path,
                                                             include_observations=False)
                    if view.artifact_id != identity:
                        raise ValueError('Publication identity changed during inspection; refresh the inventory.')
                    structure = view.to_dict()
        except (ValueError, OSError, TypeError, KeyError, RecursionError) as exc:
            error = str(exc)
            status = 400
        from .workbench_structured_routes import (_shared_graph_available, _shared_graph_asset_revision,
                                                    _structured_controller_revision)
        response = make_response(render_template('ml_lab_ui/artifacts.html', report=report,
                                 selected=selected, structure=structure, analysis=analysis, lifecycle=lifecycle, test_checkpoint=test_checkpoint, error=error,
                                 saved_network=saved_network, shared_graph_available=_shared_graph_available(),
                                 shared_graph_revision=_shared_graph_asset_revision(),
                                 shared_matrix_revision=_shared_graph_asset_revision('readonly_matrix.mjs'),
                                 graph_controller_revision=_structured_controller_revision()), status)
        response.headers['Cache-Control'] = 'no-store'
        return response
