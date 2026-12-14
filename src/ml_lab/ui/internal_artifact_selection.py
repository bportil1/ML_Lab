"""IAW-08: resolve an internal publication without flattening its topology."""
import hashlib
import json

from ml_lab.artifacts import resolve_internal_artifact, resolve_xml_collection_hia_bridge
from ml_lab.structured import StructuredContractError, source_sha256

INTERNAL_XML_KIND = 'internal_xml_collection'


def read_internal_xml(root, path, revision=None, *, artifact_id=None, population=None, include_dataset=False):
    item = resolve_internal_artifact(root, primary_path=path)
    descriptor = item.descriptor
    if descriptor.kind != 'xml_collection' or item.verification.status != 'verified':
        raise StructuredContractError('A verified XML collection publication is required.')
    if artifact_id is not None and descriptor.artifact_id != artifact_id:
        raise StructuredContractError('Publication identity changed; refresh the artifact browser.')
    from ml_lab.artifacts.discovery import _json_document, _root
    from .relational_source import INTERNAL_KIND, population_view
    manifest, _, digest = _json_document(_root(root), descriptor.primary_path)
    anchor = next(m for m in descriptor.files if m.path == descriptor.primary_path)
    if digest != anchor.sha256:
        raise StructuredContractError('Publication changed during verification.')
    if manifest.get('relationships') is not None:
        from ml_lab.artifacts.xml_relational_intake import resolve_xml_relational_dataset
        dataset = resolve_xml_relational_dataset(root, primary_path=descriptor.primary_path)
        if dataset.to_dict()['provenance'].get('artifact_id') != descriptor.artifact_id:
            raise StructuredContractError('Publication identity changed during population resolution.')
        return population_view(dataset, descriptor.primary_path,
            INTERNAL_KIND + population if population is not None else INTERNAL_XML_KIND,
            population=population, revision=revision,
            publication={'artifact_id':descriptor.artifact_id,'structural_status':'verified_complete','mapping_status':'verified'},
            file_sha=digest, include_dataset=include_dataset)
    if population is not None:
        raise StructuredContractError('Legacy publication lacks verified related populations; regenerate it.')
    bridge = resolve_xml_collection_hia_bridge(root, primary_path=descriptor.primary_path)
    if bridge.artifact_id != descriptor.artifact_id:
        raise StructuredContractError('Publication identity changed during verification.')
    source = bridge.source
    if source is None or bridge.hierarchy is None:
        raise StructuredContractError('Verified original XML hierarchy is unavailable; inspect the publication in Data.')
    summary = bridge.to_dict()
    # Only bindings actually established by IAW-06 are admissible for HIA.
    pairs = [{'node_id': node, 'variable_id': m['column']}
             for m in bridge.node_column_mappings for node in m['node_ids']] if bridge.binding else []
    pin = hashlib.sha256(json.dumps({'artifact_id': bridge.artifact_id,
        'source': source_sha256(source), 'binding': summary['binding_digest'],
        'mappings': pairs, 'status': bridge.status}, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if revision is not None and revision != pin:
        raise StructuredContractError('Internal publication changed; reopen it from the artifact browser.')
    return source, {'path': descriptor.primary_path, 'kind': INTERNAL_XML_KIND,
        'detected_adapter': INTERNAL_XML_KIND, 'sha256': pin, 'source_file_sha256': digest, 'object_id': source.object_id,
        'topology': source.topology['kind'], 'nodes': len(source.nodes), 'edges': len(source.edges),
        'rows': len(source.observations), 'variables': sorted(source.observations[0]['values']) if source.observations else [],
        'capabilities': sorted(source.capabilities), 'warnings': list(bridge.warnings), 'losses': [],
        'internal_publication': summary, 'verified_mappings': pairs}


def enforce_verified_mappings(metadata, data):
    """Enforce known source bindings; other manual sources retain explicit mapping behavior."""
    if 'verified_mappings' not in metadata:
        return
    allowed = {(m['node_id'], m['variable_id']) for m in metadata['verified_mappings']}
    mappings = []
    if 'node_id' in data or 'variable_id' in data:
        mappings.append(data)
    for key in ('mappings', 'preceding_mappings', 'neighbors', 'conditioning'):
        if key in data:
            if not isinstance(data[key], list):
                raise StructuredContractError('Invalid verified mapping list.')
            mappings.extend(data[key])
    for key in ('context', 'target'):
        if data.get(key) is not None:
            mappings.append(data[key])
    for m in mappings:
        if (not isinstance(m, dict) or not isinstance(m.get('node_id'), str)
                or not isinstance(m.get('variable_id'), str)
                or (m['node_id'], m['variable_id']) not in allowed):
            raise StructuredContractError('Mapping is not an eligible verified node-to-column binding.')


def enforce_verified_binding_plan(metadata, raw):
    if 'verified_mappings' not in metadata or raw is None:
        return
    from ml_lab.structured import ObservationBindingPlan
    plan = ObservationBindingPlan.from_dict(raw)
    for binding in plan.variables:
        if len(binding.node_ids) != 1 or binding.merged_sources:
            raise StructuredContractError('Verified source bindings cannot merge source nodes.')
        enforce_verified_mappings(metadata, {'node_id': binding.node_ids[0],
                                             'variable_id': binding.variable_id})
