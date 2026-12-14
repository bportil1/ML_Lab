"""IAW-07: project-bound, read-only internal publication browser."""
from pathlib import Path

from flask import Blueprint, render_template, request, make_response

from ml_lab.artifacts import (inspect_artifact_lifecycle, resolve_internal_artifact,
                              resolve_xml_collection_hia_bridge)


def install_artifact_routes(blueprint: Blueprint, *, project_root: Path) -> None:
    @blueprint.get('/workbench/artifacts')
    def workbench_artifacts():
        report = selected = structure = analysis = lifecycle = None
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
                if item.authority == 'hia_analysis_publication' and item.verification.status == 'verified':
                    from ml_lab.artifacts.analysis_publication import inspect_analysis_publication
                    checked, doc, lineage = inspect_analysis_publication(project_root, path)
                    if checked.verification.status != 'verified' or checked.descriptor.artifact_id != identity:
                        raise ValueError('Analysis publication changed during inspection.')
                    analysis = {'source': doc['source'], 'configuration': doc['configuration'],
                                'software': doc['software'], 'report_schema': doc['report']['schema'],
                                'report': doc['report'],
                                'lineage': lineage}
                if inspect:
                    if item.verification.status != 'verified' or item.descriptor.kind != 'xml_collection':
                        raise ValueError('Structure inspection requires a verified XML collection.')
                    view = resolve_xml_collection_hia_bridge(project_root, primary_path=path,
                                                             include_observations=False)
                    if view.artifact_id != identity:
                        raise ValueError('Publication identity changed during inspection; refresh the inventory.')
                    structure = view.to_dict()
        except (ValueError, OSError, TypeError) as exc:
            error = str(exc)
            status = 400
        response = make_response(render_template('ml_lab_ui/artifacts.html', report=report,
                                 selected=selected, structure=structure, analysis=analysis, lifecycle=lifecycle, error=error), status)
        response.headers['Cache-Control'] = 'no-store'
        return response
