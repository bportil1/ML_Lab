"""IAW-07: project-bound, read-only internal publication browser."""
from pathlib import Path

from flask import Blueprint, render_template, request, make_response

from ml_lab.artifacts import (discover_internal_artifacts, resolve_internal_artifact,
                              resolve_xml_collection_hia_bridge)


def install_artifact_routes(blueprint: Blueprint, *, project_root: Path) -> None:
    @blueprint.get('/workbench/artifacts')
    def workbench_artifacts():
        report = selected = structure = None
        error = None
        status = 200
        path = request.args.get('primary_path')
        identity = request.args.get('artifact_id')
        inspect = request.args.get('inspect') == 'structure'
        try:
            if path is None and identity is None and not inspect:
                report = discover_internal_artifacts(project_root).to_dict()
            else:
                if not path or not identity:
                    raise ValueError('Select a publication from the artifact inventory.')
                item = resolve_internal_artifact(project_root, primary_path=path)
                if item.descriptor.artifact_id != identity:
                    raise ValueError('Publication identity changed; refresh the inventory.')
                selected = item.to_dict()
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
                                 selected=selected, structure=structure, error=error), status)
        response.headers['Cache-Control'] = 'no-store'
        return response
