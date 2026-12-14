"""Domain-neutral bridge to the ML-UW-27..35 scientific APIs.

Source adapters interpret the originating format; the analysis engines only
receive validated StructuredObject instances. This module has no Flask, SQLite,
network, training or automatic artifact-writing dependencies.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from .structured_source_intake import project_source, delimited_to_structured, xml_collection_manifest_to_structured, registered_matrix_to_structured

from ml_lab.structured import (
    StructuredObject, StructuredContractError, TransformationPlan, transform,
    describe_structure, describe_observations, describe_nested_variance,
    estimate_information, ProbabilisticModelSpec, fit_categorical_model,
    query_exact, ComparisonCandidate, ComparisonStudy, compare_representations,
)
from ml_lab.structured.adapters import cross_module_adapters

KINDS = ('structured', 'json', 'xml_collection', 'node_edge', 'xml_structure',
         'hierarchy_handoff', 'pypique_graph', 'pypique_graph_directed',
         'pypique_graph_undirected', 'pypique_backing', 'shared_graph')
LOCAL_FILE_KINDS = ('auto', 'xml_file', 'tabular') + KINDS
def _max_interactive_source_bytes() -> int | None:
    """Optional deployment guard, not a hardcoded graph-intake truncation.

    Zero (the default) means no artificial source-size rejection. Normal
    operating-system memory and the format's own safety checks still apply.
    Administrators may set a positive byte limit for constrained hosts.
    """
    configured = os.environ.get('ML_LAB_STRUCTURED_MAX_SOURCE_BYTES', '0')
    try:
        limit = int(configured)
    except (ValueError, TypeError) as exc:
        raise StructuredContractError('ML_LAB_STRUCTURED_MAX_SOURCE_BYTES must be a nonnegative integer') from exc
    if limit < 0:
        raise StructuredContractError('ML_LAB_STRUCTURED_MAX_SOURCE_BYTES must be nonnegative')
    return limit or None


def _strict_json(text):
    def pairs(items):
        record = {}
        for k, v in items:
            if k in record:
                raise StructuredContractError('duplicate JSON field: ' + k)
            record[k] = v
        return record
    def no_constant(value):
        raise StructuredContractError('nonfinite JSON number: ' + value)
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=no_constant)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise StructuredContractError('invalid JSON: ' + str(exc)) from exc


def _reject_analysis_input(payload):
    from ml_lab.artifacts.analysis_publication import SCHEMA, NETWORK_PUBLICATION_SCHEMA, REPORT_SCHEMAS
    from ml_lab.structured.network_information import SCHEMA as NETWORK_REPORT
    if isinstance(payload, dict) and isinstance(payload.get('schema'), str) and payload['schema'] in (
            {SCHEMA, NETWORK_PUBLICATION_SCHEMA, NETWORK_REPORT} | REPORT_SCHEMAS):
        raise StructuredContractError('Saved analysis is a result, not an observation input. Open it in Internal Artifacts.')


def read_source(root, path, kind, sha256=None, *, include_dataset=False):
    """Explicit project-relative artifact, no symlinks, no DB, SHA-pinned."""
    from .internal_artifact_selection import INTERNAL_XML_KIND, read_internal_xml
    from .relational_source import INTERNAL_KIND, EXTERNAL_KIND, RELATED_SCHEMA, read_related_tables, population_view
    from ml_lab.structured import HierarchicalDataset
    from ml_lab.structured.relational import RELATIONAL_SCHEMA
    if kind == INTERNAL_XML_KIND:
        return read_internal_xml(root, path, sha256, include_dataset=include_dataset)
    if isinstance(kind, str) and kind.startswith(INTERNAL_KIND):
        return read_internal_xml(root, path, sha256, population=kind[len(INTERNAL_KIND):], include_dataset=include_dataset)
    selected_population = kind[len(EXTERNAL_KIND):] if isinstance(kind, str) and kind.startswith(EXTERNAL_KIND) else None

    if kind not in LOCAL_FILE_KINDS and not (isinstance(kind, str) and kind.startswith(('paths:', EXTERNAL_KIND))):
        raise StructuredContractError('Choose a supported source adapter.')
    selected, relative = project_source(root, path)
    max_source_bytes = _max_interactive_source_bytes()
    if max_source_bytes is not None and selected.stat().st_size > max_source_bytes:
        raise StructuredContractError('Source exceeds configured ML_LAB_STRUCTURED_MAX_SOURCE_BYTES limit.')
    raw = selected.read_bytes()
    if max_source_bytes is not None and len(raw) > max_source_bytes:
        raise StructuredContractError('Source exceeds configured ML_LAB_STRUCTURED_MAX_SOURCE_BYTES limit.')
    fingerprint = hashlib.sha256(raw).hexdigest()
    # Explicit StructuredObject views are byte-pinned, not interpretation-pinned.
    # Reject changed bytes before parsing (including invalid replacement JSON).
    if kind == 'structured' and sha256 is not None and sha256 != fingerprint:
        raise StructuredContractError('Source changed: select it again.')
    suffix = selected.suffix.lower()
    from ml_lab.data.matrix_registration import has_matrix_manifest
    if relative.endswith(('.csv.matrix.json', '.tsv.matrix.json')) and kind == 'auto':
        # The companion is metadata, not a population of independent records.
        return read_source(root, relative.removesuffix('.matrix.json'), 'auto', sha256,
                           include_dataset=include_dataset)
    matrix_source = suffix in ('.csv', '.tsv') and has_matrix_manifest(selected)
    # A selected collection table is not an unrelated flat CSV, even if its
    # header names resemble paths. A present but invalid manifest fails closed.
    if suffix in ('.csv', '.tsv') and (kind in ('auto', 'tabular') or kind.startswith('paths:')):
        companion = selected.with_name(selected.name + '.collection.json')
        from ml_lab.data.xml_population_matrix import discover_collection_manifest
        from ml_lab.data.xml_null_export import verify_null_aware_collection_table
        try:
            discovered = discover_collection_manifest(selected)
            if discovered is not None:
                if matrix_source:
                    raise ValueError('Conflicting matrix and collection manifests')
                if discovered == companion:
                    return read_source(root, relative + '.collection.json', 'auto', sha256, include_dataset=include_dataset)
                member = verify_null_aware_collection_table(selected, manifest=discovered)
                manifest_relative = discovered.relative_to(Path(root).resolve()).as_posix()
                return read_internal_xml(root, manifest_relative, sha256, population=member['name'],
                                         include_dataset=include_dataset)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise StructuredContractError('Invalid collection companion or population: ' + str(exc)) from exc
    if kind == 'auto' or selected_population is not None:
        if selected_population is not None and suffix != '.json':
            raise StructuredContractError('Related population selection requires its JSON descriptor.')
        if suffix == '.xml':
            adapter = 'xml_file'
        elif suffix in ('.csv', '.tsv'):
            adapter = 'tabular'
        else:
            try:
                parsed = _strict_json(raw.decode('utf-8-sig'))
            except UnicodeError as exc:
                raise StructuredContractError('Source must be UTF-8 JSON.') from exc
            schema = parsed.get('schema') if isinstance(parsed, dict) else None
            if relative.endswith(('.csv.collection.json', '.tsv.collection.json')) and schema != 'ml-lab.xml-collection-materialization@1':
                raise StructuredContractError('Invalid collection companion manifest; repair the publication in Data.')
            _reject_analysis_input(parsed)
            if schema in (RELATIONAL_SCHEMA, RELATED_SCHEMA):
                dataset = (HierarchicalDataset.from_dict(parsed) if schema == RELATIONAL_SCHEMA else
                           read_related_tables(root, parsed, descriptor_path=relative, descriptor_sha256=fingerprint,
                                               max_source_bytes=max_source_bytes))
                return population_view(dataset, relative, kind, population=selected_population,
                                       revision=sha256, file_sha=fingerprint, include_dataset=include_dataset)
            if selected_population is not None:
                raise StructuredContractError('Selected related-table descriptor changed.')
            if isinstance(schema, str) and schema.startswith(('ml-lab.hierarchical-dataset@', 'ml-lab.related-delimited-tables@')):
                raise StructuredContractError('Unsupported relational source schema: ' + schema)
            if isinstance(schema, str) and schema.startswith(('ml-lab.hierarchy-handoff@', 'ml-lab.structured-object@', 'ml-lab.node-edge@', 'pah-shared.graph@', 'ml-lab.xml-structure@')) and schema not in ('ml-lab.hierarchy-handoff@1', 'ml-lab.structured-object@1', 'ml-lab.node-edge@1', 'pah-shared.graph@1', 'ml-lab.xml-structure@2'):
                raise StructuredContractError('Unsupported structured artifact schema: ' + schema)
            adapter = {
                'ml-lab.structured-object@1': 'structured',
                'ml-lab.xml-collection-materialization@1': 'xml_collection',
                'ml-lab.xml-structure@2': 'xml_structure',
                'ml-lab.node-edge@1': 'node_edge',
                'ml-lab.hierarchy-handoff@1': 'hierarchy_handoff',
                'pah-shared.graph@1': 'shared_graph',
                'pypique.concluded_graph': 'pypique_graph',
            }.get(schema if isinstance(schema, str) else None, 'json')
            # Avoid hiding typed exports that omitted the optional node-edge schema.
            if adapter == 'json' and isinstance(parsed, dict) and {'nodes', 'edges', 'topology'} <= set(parsed):
                adapter = 'node_edge'
    else:
        adapter = kind
    if adapter == 'xml_file':
        if suffix != '.xml':
            raise StructuredContractError('Raw XML adapter requires an .xml file.')
        from ml_lab.data.xml_ingest import inspect_xml_structure, XmlSafetyError
        from ml_lab.structured.adapters import XMLStructureAdapter
        from xml.etree.ElementTree import ParseError
        try:
            profile = inspect_xml_structure(selected, source_sha256=fingerprint,
                                            max_source_bytes=max(1, len(raw)))
        except (ParseError, XmlSafetyError, LookupError, UnicodeError) as exc:
            raise StructuredContractError(f'Invalid XML structure: {exc}') from exc
        if hashlib.sha256(selected.read_bytes()).hexdigest() != fingerprint:
            raise StructuredContractError('Source changed during XML inspection; select again.')
        outcome = XMLStructureAdapter().adapt(profile)
        obj, warnings, losses = outcome.object, list(outcome.warnings), list(outcome.losses)
        warnings.append('Raw XML was safely inspected as a canonical path profile; no aligned observation rows were inferred.')
    elif adapter == 'tabular' or adapter.startswith('paths:'):
        if suffix not in ('.csv', '.tsv'):
            raise StructuredContractError('Tabular adapter requires a .csv or .tsv file.')
        policy = 'auto' if kind == 'auto' else 'flat' if kind == 'tabular' else kind
        if matrix_source:
            obj, warnings, losses = registered_matrix_to_structured(
                selected, relative_path=relative, sha256=fingerprint, header_policy=policy,
                max_source_bytes=max_source_bytes)
        else:
            obj, warnings, losses = delimited_to_structured(
                raw, relative_path=relative, sha256=fingerprint,
                delimiter='\t' if suffix == '.tsv' else ',', header_policy=policy)
    else:
        if suffix != '.json':
            raise StructuredContractError('This source adapter requires .json. Choose Auto for XML/CSV/TSV files.')
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeError as exc:
            raise StructuredContractError('Source must be UTF-8 JSON.') from exc
        if adapter == 'structured':
            obj = StructuredObject.from_json(text)
            warnings, losses = [], []
        elif adapter == 'xml_collection':
            manifest = _strict_json(text)
            # Auto is topology-first. Legacy explicit table import remains
            # available, but must never masquerade as original hierarchy.
            provenance = manifest.get('provenance', {}) if isinstance(manifest, dict) else {}
            if not isinstance(provenance, dict) or provenance.get('status') not in (None, 'recorded', 'not_recorded'):
                raise StructuredContractError('Invalid collection provenance; repair the publication in Data.')
            if kind == 'auto' and provenance.get('status') == 'recorded':
                try:
                    return read_internal_xml(root, relative, sha256, include_dataset=include_dataset)
                except (ValueError, OSError, TypeError, KeyError) as exc:
                    raise StructuredContractError('Verified collection cannot be opened: ' + str(exc) + ' Inspect the publication in Data; legacy table-only import is an explicit alternative.') from exc
            if kind == 'auto':
                warnings_legacy = True
            else:
                warnings_legacy = False
            obj, warnings, losses = xml_collection_manifest_to_structured(
                root, selected, relative, manifest,
                manifest_sha256=fingerprint, max_source_bytes=max_source_bytes,
            )
            if warnings_legacy:
                warnings.append("Legacy table-only manifest: no recorded producer provenance. Original hierarchy is not available.")
        else:
            payload = _strict_json(text)
            _reject_analysis_input(payload)
            if isinstance(payload, dict) and payload.get('schema') == 'ml-lab.xml-collection-materialization@1':
                raise StructuredContractError('This is an XML collection manifest: select Auto or XML collection manifest format.')
            outcome = cross_module_adapters().adapt(adapter, payload)
            obj, warnings, losses = outcome.object, list(outcome.warnings), list(outcome.losses)
    topology_policy = obj.provenance.get('topology_policy')
    is_header = topology_policy == 'header_encoded_hierarchy'
    # Pin both interpretation and source bytes for path-derived trees. Old flat
    # selections remain compatible; a stale auto selection must be reopened.
    revision = fingerprint
    if is_header:
        revision = hashlib.sha256(json.dumps(['header-hierarchy@1', relative, fingerprint,
            obj.provenance['header_policy']], ensure_ascii=False).encode()).hexdigest()
        adapter = 'header_hierarchy'
    if matrix_source:
        revision = hashlib.sha256(json.dumps(['verified-matrix@2', relative, fingerprint,
            obj.provenance['matrix_manifest_sha256'], obj.provenance['matrix_provenance_sha256'],
            obj.provenance['header_policy']],
            ensure_ascii=False).encode()).hexdigest()
    if sha256 is not None and revision != sha256:
        raise StructuredContractError('Source or header interpretation changed: select it again.')
    meta = {'path': relative, 'kind': kind, 'detected_adapter': adapter, 'sha256': revision,
            'source_file_sha256': fingerprint, 'topology_policy': topology_policy or ('flat_table' if adapter == 'tabular' else None),
            'object_id': obj.object_id, 'topology': obj.topology['kind'],
            'nodes': len(obj.nodes), 'edges': len(obj.edges), 'rows': len(obj.observations),
            'variables': sorted(obj.observations[0]['values']) if obj.observations else [],
            'capabilities': sorted(obj.capabilities), 'warnings': warnings, 'losses': losses}
    if matrix_source:
        meta['matrix_manifest_sha256'] = obj.provenance['matrix_manifest_sha256']
        meta['matrix_provenance_sha256'] = obj.provenance['matrix_provenance_sha256']
    if is_header:
        meta['header_policy'] = obj.provenance['header_policy']
        meta['verified_mappings'] = [dict(m) for m in obj.provenance['column_bindings']]
        meta['mapping_origin'] = 'exact_header_binding'
        meta['header_preview'] = [{'path': n['attributes'].get('path_segments', (n['label'],)),
                                   'column': n['attributes']['column']}
                                  for n in obj.nodes if 'column' in n.get('attributes', {})]
    elif adapter in ('tabular', 'xml_collection'):
        # These adapters themselves construct exact column nodes from the
        # physical table header. Do not infer bindings from arbitrary graph
        # labels or user-supplied StructuredObject attributes.
        meta['verified_mappings'] = [{'node_id': n['id'], 'variable_id': n['attributes']['column']}
                                     for n in obj.nodes if n['kind'] == 'column' and 'column' in n['attributes']]
        meta['mapping_origin'] = 'exact_table_column_binding'
    return obj, meta


def _names(text):
    if not isinstance(text, str):
        raise StructuredContractError('invalid variable selection')
    parts = tuple(p.strip() for p in text.split(',') if p.strip())
    if len(parts) != len(set(parts)):
        raise StructuredContractError('variable names must be unique')
    return parts



# Native multi-selects submit exact repeated values. The marker distinguishes an
# intentional empty selection from legacy comma-separated clients, including
# identifiers containing commas or significant leading/trailing whitespace.
_SELECTION_FIELDS = ('variables', 'numeric', 'groups', 'given', 'roots',
                     'projection', 'predictors', 'retained', 'query')
_SINGLE_FIELDS = ('value', 'x', 'y', 'target', 'group')


def selected_names(form, name):
    if form.get(name + '__selection') == '1':
        if not hasattr(form, 'getlist'):
            raise StructuredContractError('exact selection requires repeated form values')
        parts = tuple(form.getlist(name))
        if any(not isinstance(part, str) or not part for part in parts) or len(parts) != len(set(parts)):
            raise StructuredContractError('selected identifiers must be nonempty and unique')
        return parts
    return _names(str(form.get(name, '')))


def selection_fields(form):
    """Render prior choices without inventing stale options or splitting exact IDs."""
    result = {}
    for name in _SELECTION_FIELDS:
        try:
            result[name] = list(selected_names(form, name))
        except StructuredContractError:
            result[name] = []
    for name in _SINGLE_FIELDS:
        value = form.get(name, '')
        result[name] = [value] if value else []
    return result


def model_query_ids(text):
    """UI hints only; the existing ProbabilisticModelSpec validates the model."""
    try:
        obj = json.loads(text)
        variables = obj.get('variables', []) if isinstance(obj, dict) else []
        if not isinstance(variables, list):
            return []
        return list(dict.fromkeys(v['id'] for v in variables
                    if isinstance(v, dict) and isinstance(v.get('id'), str) and v['id']))
    except (ValueError, TypeError, RecursionError):
        return []

def _integer(text, low, high=None):
    try:
        val = int(text)
    except (ValueError, TypeError) as exc:
        raise StructuredContractError('invalid integer option') from exc
    if val < low or (high is not None and val > high):
        raise StructuredContractError(f'integer must be >= {low}')
    return val


def _number(text, low, high):
    try:
        val = float(text)
    except (ValueError, TypeError) as exc:
        raise StructuredContractError('invalid numeric option') from exc
    if not math.isfinite(val) or not low <= val <= high:
        raise StructuredContractError('nonfinite or out-of-range numeric option')
    return val


def independent_draft(source, variables):
    """Never invent source-to-probability edges or probability parameters."""
    if not variables:
        raise StructuredContractError('draft requires at least one observed categorical variable')
    source.require_aligned(variables)
    specs = []
    for name in variables:
        cells = [row['values'][name] for row in source.observations]
        if any(cell['status'] in ('present', 'empty') and type(cell['value']) is not str for cell in cells):
            raise StructuredContractError(name + ': categorical draft requires string values')
        states = sorted({cell['value'] for cell in cells if cell['status'] in ('present', 'empty')})
        if len(states) < 2:
            raise StructuredContractError(name + ': need at least 2 observed categorical states')
        specs.append({'id': name, 'observed_variable': name, 'states': states})
    return {'schema': 'ml-lab.probabilistic-model@1', 'model_type': 'discrete_bayesian_network',
            'variables': specs, 'arcs': [],
            'conditionals': [{'variable_id': x['id'], 'family': 'categorical',
                              'status': 'unfitted', 'rows': []} for x in specs],
            'missing_policy': 'complete_case',
            'provenance': {'authored_as': 'unfitted_independent_UI_draft',
                           'warning': 'No dependencies or CPTs inferred from source graph.'}}


def analyze(source, section, action, form):
    """Return (scientific report, optional object/model JSON artifact)."""
    get = lambda name, default='': str(form.get(name, default))
    if section == 'data' and action == 'structure':
        return describe_structure(source), None
    if section == 'profiling':
        if action == 'structure':
            return describe_structure(source), None
        if action == 'observations':
            return describe_observations(source, variables=selected_names(form, 'variables'),
                                         numeric_variables=selected_names(form, 'numeric')), None
        if action == 'variance':
            return describe_nested_variance(source, value_variable=get('value'),
                                            group_levels=selected_names(form, 'groups')), None
        if action == 'information':
            bins = _strict_json(get('bins', '{}'))
            if not isinstance(bins, dict):
                raise StructuredContractError('bins must be a JSON mapping')
            return estimate_information(source, measure=get('measure', 'mutual_information'),
                x=get('x'), y=get('y') or None, given=selected_names(form, 'given'),
                bins=bins, missing_policy=get('missing', 'complete_case'),
                min_samples=_integer(get('min_samples', '2'), 2),
                min_stratum_samples=_integer(get('min_stratum', '2'), 1)), None
    if section == 'representation' and action == 'transform':
        mode = get('mode', 'full')
        plan = TransformationPlan(mode=mode,
            max_depth=_integer(get('depth', '1'), 0) if mode in ('depth', 'aggregate') else None,
            roots=selected_names(form, 'roots') if mode == 'subtree' else (),
            variables=selected_names(form, 'projection') or None)
        outcome = transform(source, plan)
        return {'schema': 'ml-lab.structured-ui-transform@1', 'audit': outcome.audit,
                'source': describe_structure(source),
                'result': describe_structure(outcome.object)}, outcome.object.to_dict()
    if section == 'comparison' and action == 'compare':
        target, predictors, retained = get('target'), selected_names(form, 'predictors'), selected_names(form, 'retained')
        if not retained or not set(retained) <= set(predictors):
            raise StructuredContractError('retained predictors must be a nonempty subset')
        candidates = [ComparisonCandidate('full', TransformationPlan('full'), predictors)]
        if 'rooted_hierarchy' in source.capabilities:
            candidates.append(ComparisonCandidate('partial', TransformationPlan('depth',
                max_depth=_integer(get('depth', '1'), 0),
                variables=(target,) + retained), retained))
        candidates.append(ComparisonCandidate('flat', TransformationPlan('flat',
            variables=(target,) + retained), retained))
        study = ComparisonStudy(target=target, candidates=tuple(candidates),
            group_variable=get('group') or None,
            acknowledge_independent_rows=get('independent') == '1',
            seed=_integer(get('seed', '17'), 0, 2**32 - 1),
            holdout_fraction=_number(get('holdout', '0.25'), 0.05, 0.5),
            pseudocount=_number(get('pseudocount', '1'), 0.00001, 1000),
            min_train_rows=_integer(get('min_train', '5'), 1),
            min_test_rows=_integer(get('min_test', '2'), 1))
        return compare_representations(source, study), None
    if section == 'tools':
        if action == 'draft':
            payload = independent_draft(source, selected_names(form, 'variables'))
            return {'schema': 'ml-lab.structured-ui-draft@1', 'draft': payload}, payload
        if action in ('validate', 'fit', 'query', 'fit_query'):
            spec = get('model_json')
            model = ProbabilisticModelSpec.from_json(spec, source=source)
            if action == 'validate':
                return {'audit': model.audit, 'model_id': model.model_id}, model.to_dict()
            fit = None
            if action in ('fit', 'fit_query'):
                result = fit_categorical_model(model, source=source,
                    pseudocount=_number(get('pseudocount', '1'), 0, 1000),
                    min_complete_rows=_integer(get('min_complete', '2'), 1),
                    min_parent_rows=_integer(get('min_parent', '1'), 0),
                    replace_specified=get('replace') == '1')
                model, fit = result.model, result.report
            if action == 'fit':
                return {'fit': fit, 'model': model.to_dict()}, model.to_dict()
            evidence = _strict_json(get('evidence', '{}'))
            if not isinstance(evidence, dict) or any(type(k) is not str or type(v) is not str for k,v in evidence.items()):
                raise StructuredContractError('evidence must map string variable IDs to string states')
            query = query_exact(model, variables=selected_names(form, 'query'), evidence=evidence,
                                max_assignments=(_integer(get('max_assignments'), 1) if get('max_assignments').strip() else None))
            return {'fit': fit, 'query': query, 'model_id': model.model_id}, model.to_dict()
    raise StructuredContractError('unsupported structured operation')
