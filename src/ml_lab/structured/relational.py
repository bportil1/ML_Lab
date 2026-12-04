"""WCS-09: domain-neutral logical dataset and explicitly linked populations.

This is an in-memory contract, not an importer or a statistical join. It validates
referential integrity and exact mappings against the supplied topology. Producer
file checksums and the truth of declared coverage remain adapter responsibilities.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from .bindings import ObservationBindingPlan, VariableBinding, source_sha256
from .contracts import OBSERVATION_UNITS, StructuredContractError
from .object import (
    StructuredObject, _canonical_json, _fields, _freeze, _identifier,
    _json_data, _mapping, _sequence, _thaw, _unique_json_pairs,
    _reject_json_constant, _validate_cell,
)

RELATIONAL_SCHEMA = 'ml-lab.hierarchical-dataset@1'
_COVERAGE = frozenset({'complete', 'unknown', 'missing'})
_TOP = frozenset({'schema', 'structure', 'populations', 'provenance', 'legacy_object_id'})
_POP = frozenset({'population_id', 'anchor_node_id', 'observation_unit', 'variables',
                  'bindings', 'parent', 'coverage', 'records', 'provenance'})
_RECORD = frozenset({'observation_id', 'parent_record_id', 'values', 'source_ref',
                     'lineage', 'metadata'})


def _error(message: str) -> None:
    raise StructuredContractError(message)


def _names(raw: object, where: str) -> list[str]:
    names = [_identifier(v, where) for v in _sequence(raw, where)]
    if len(names) != len(set(names)):
        _error(f'{where}: duplicate identities')
    return names


def _state(value: object, where: str) -> str:
    if not isinstance(value, str) or value not in _COVERAGE:
        _error(f'{where}: invalid coverage state')
    return value


def _population(raw: object, nodes: set[str]) -> dict[str, Any]:
    p = _mapping(raw, 'population')
    _fields(p, _POP, _POP, 'population')
    pid = _identifier(p['population_id'], 'population_id')
    anchor = p['anchor_node_id']
    if anchor is not None and _identifier(anchor, 'anchor_node_id') not in nodes:
        _error(f'{pid}: unknown anchor node')
    unit = p['observation_unit']
    if not isinstance(unit, str) or unit not in OBSERVATION_UNITS:
        _error(f'{pid}: unsupported observation unit')
    variables = _names(p['variables'], f'{pid}.variables')
    columns = set(variables)
    bindings = []
    seen = set()
    for raw_binding in _sequence(p['bindings'], f'{pid}.bindings'):
        binding = VariableBinding.from_dict(_json_data(raw_binding, 'binding'))
        if binding.variable_id not in columns or binding.variable_id in seen:
            _error(f'{pid}: unknown or duplicate bound variable')
        if not set(binding.node_ids) <= nodes:
            _error(f'{pid}: binding refers to an unknown structural node')
        seen.add(binding.variable_id)
        bindings.append(binding.to_dict())
    parent = p['parent']
    if parent is not None:
        parent = _mapping(parent, f'{pid}.parent')
        fields = frozenset({'population_id', 'min_children', 'max_children'})
        _fields(parent, fields, fields, f'{pid}.parent')
        _identifier(parent['population_id'], 'parent population ID')
        lo, hi = parent['min_children'], parent['max_children']
        if type(lo) is not int or lo < 0 or (hi is not None and
                (type(hi) is not int or hi < lo)):
            _error(f'{pid}: invalid declared child cardinality')
    coverage = _mapping(p['coverage'], f'{pid}.coverage')
    fields = frozenset({'default', 'by_parent'})
    _fields(coverage, fields, fields, f'{pid}.coverage')
    _state(coverage['default'], 'default coverage')
    overrides = _mapping(coverage['by_parent'], 'per-parent coverage')
    if parent is None and overrides:
        _error(f'{pid}: root population cannot have per-parent coverage')
    for key, value in overrides.items():
        _identifier(key, 'coverage parent record ID')
        _state(value, 'per-parent coverage')
    records = []
    ids = set()
    for raw_record in _sequence(p['records'], f'{pid}.records'):
        r = _mapping(raw_record, 'record')
        _fields(r, _RECORD, frozenset({'observation_id', 'parent_record_id', 'values'}), 'record')
        rid = _identifier(r['observation_id'], 'observation_id')
        if rid in ids:
            _error(f'{pid}: duplicate record ID {rid!r}')
        ids.add(rid)
        if parent is None:
            if r['parent_record_id'] is not None:
                _error(f'{pid}: root record cannot reference a parent')
        else:
            _identifier(r['parent_record_id'], 'parent_record_id')
        values = _mapping(r['values'], 'record values')
        if set(values) != columns:
            _error(f'{pid}/{rid}: records must contain exactly the declared variables; use explicit null cells')
        for name, cell in values.items():
            _validate_cell(cell, f'{pid}/{rid}/{name}')
        for key in ('source_ref', 'metadata'):
            if key in r:
                _mapping(r[key], key)
        records.append(_json_data(r, 'record'))
    if parent is None and coverage['default'] == 'missing' and records:
        _error(f'{pid}: missing population cannot contain observed records')
    _mapping(p['provenance'], 'population provenance')
    result = _json_data(p, 'population')
    result['bindings'] = bindings
    result['records'] = records
    return result


def _normalize(raw: object) -> dict[str, Any]:
    data = _mapping(raw, 'hierarchical dataset')
    _fields(data, _TOP, _TOP - {'legacy_object_id'}, 'hierarchical dataset')
    if data['schema'] != RELATIONAL_SCHEMA:
        _error('unsupported hierarchical dataset schema')
    structure = StructuredObject.from_dict(data['structure'])
    if structure.observations:
        _error('structure must be topology-only; observations belong to populations')
    nodes = {node['id'] for node in structure.nodes}
    pops = [_population(p, nodes) for p in _sequence(data['populations'], 'populations')]
    by_id = {p['population_id']: p for p in pops}
    if len(by_id) != len(pops):
        _error('duplicate population ID')
    record_ids = {pid: {r['observation_id'] for r in p['records']} for pid, p in by_id.items()}
    children: dict[str, list[str]] = {pid: [] for pid in by_id}
    roots = deque()
    for pid, p in by_id.items():
        rel = p['parent']
        if rel is None:
            roots.append(pid)
            continue
        parent_id = rel['population_id']
        if parent_id not in by_id:
            _error(f'{pid}: unknown parent population')
        children[parent_id].append(pid)
        parent_records = record_ids[parent_id]
        overrides = p['coverage']['by_parent']
        if not set(overrides) <= parent_records:
            _error(f'{pid}: coverage refers to an unknown parent record')
        counts = Counter(r['parent_record_id'] for r in p['records'])
        if not counts.keys() <= parent_records:
            _error(f'{pid}: dangling parent record reference')
        for rid in parent_records:
            count = counts[rid]
            state = overrides.get(rid, p['coverage']['default'])
            if state == 'missing' and count:
                _error(f'{pid}: missing child evidence conflicts with observed records')
            if rel['max_children'] is not None and count > rel['max_children']:
                _error(f'{pid}: maximum declared cardinality violated')
            if state == 'complete' and count < rel['min_children']:
                _error(f'{pid}: minimum declared cardinality violated')
    visited = 0
    while roots:
        pid = roots.popleft()
        visited += 1
        roots.extend(children[pid])
    if visited != len(pops):
        _error('cycle in declared population containment')
    _mapping(data['provenance'], 'dataset provenance')
    result = {'schema': RELATIONAL_SCHEMA, 'structure': structure.to_dict(),
              'populations': pops, 'provenance': _json_data(data['provenance'], 'provenance')}
    if 'legacy_object_id' in data:
        result['legacy_object_id'] = _identifier(data['legacy_object_id'], 'legacy object ID')
        if len(pops) != 1 or pops[0]['parent'] is not None or pops[0]['observation_unit'] != structure.observation_unit:
            _error('legacy identity requires a single matching root population')
        # A claimed legacy identity must be representable by the original contract.
        legacy_source = _project(result, pops[0], legacy=True)
        if pops[0]['provenance'].get('source_digest') != source_sha256(legacy_source):
            _error('legacy source fingerprint mismatch')
    return result


def _project(data: Mapping[str, Any], p: Mapping[str, Any], *, legacy: bool = False) -> StructuredObject:
    source = _thaw(data['structure'])
    source.pop('object_id')
    source['topology'].pop('capabilities')
    source['observation_unit'] = p['observation_unit']
    source['observations'] = [{k: _thaw(v) for k, v in r.items() if k != 'parent_record_id'}
                              for r in p['records']]
    if legacy:
        source['object_id'] = data['legacy_object_id']
    else:
        if p['records'] and not p['variables']:
            _error('occurrence-only population has no variables for statistical projection')
        for raw, row in zip(p['records'], source['observations']):
            row['metadata'] = {
                'original_metadata': row.get('metadata', {}),
                'relational_record_ref': {
                    'population_id': p['population_id'],
                    'record_id': raw['observation_id'],
                    'parent_population_id': p['parent']['population_id'] if p['parent'] else None,
                    'parent_record_id': raw['parent_record_id'],
                },
            }
        # Keep population identity in the projected source fingerprint. A projection
        # is a single-population view, never a join or proof of independence.
        source['provenance'] = dict(source['provenance'], relational_projection={
            'dataset_digest': _digest(data), 'population_id': p['population_id'],
            'row_independence_verified': False,
        })
    return StructuredObject.from_dict(source)


def _digest(data: Mapping[str, Any]) -> str:
    return 'sha256:' + hashlib.sha256(_canonical_json(_thaw(data)).encode('utf-8')).hexdigest()


@dataclass(frozen=True, slots=True)
class HierarchicalDataset:
    """Immutable, versioned topology + population forest, with no physical file assumptions."""

    _payload: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, '_payload', _freeze(_normalize(self._payload)))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> 'HierarchicalDataset':
        return cls(raw)

    @classmethod
    def from_json(cls, text: str | bytes | bytearray) -> 'HierarchicalDataset':
        try:
            raw = json.loads(text, object_pairs_hook=_unique_json_pairs, parse_constant=_reject_json_constant)
        except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise StructuredContractError(f'invalid hierarchical dataset JSON: {exc}') from exc
        return cls(raw)

    @classmethod
    def from_structured_object(cls, source: StructuredObject, *,
                               bindings: tuple[VariableBinding, ...] = ()) -> 'HierarchicalDataset':
        """Lossless legacy migration; do not infer mappings or complete population coverage."""
        if not isinstance(source, StructuredObject):
            _error('source must be a validated StructuredObject')
        if any(not isinstance(b, VariableBinding) for b in bindings):
            _error('legacy bindings must be explicit VariableBinding objects')
        structure = source.to_dict()
        observations = structure.pop('observations')
        structure['observations'] = []
        structure.pop('object_id')
        structure['topology'].pop('capabilities')
        return cls.from_dict({'schema': RELATIONAL_SCHEMA, 'structure': structure,
            'legacy_object_id': source.object_id, 'provenance': {'origin': 'structured_object@1'},
            'populations': [{'population_id': 'legacy', 'anchor_node_id': None,
                'observation_unit': source.observation_unit,
                'variables': list(observations[0]['values']) if observations else [],
                'bindings': [b.to_dict() for b in bindings], 'parent': None,
                'coverage': {'default': 'unknown', 'by_parent': {}},
                'records': [dict(r, parent_record_id=None) for r in observations],
                'provenance': {'source_digest': source_sha256(source)}}]})

    def to_structured_object(self) -> StructuredObject:
        """Exact legacy round-trip only; never silently flatten multiple populations."""
        if 'legacy_object_id' not in self._payload:
            _error('explicit population projection required for a relational dataset')
        return _project(self._payload, self.populations[0], legacy=True)

    @property
    def populations(self) -> tuple[Mapping[str, Any], ...]:
        return self._payload['populations']

    @property
    def structure(self) -> StructuredObject:
        return StructuredObject.from_dict(_thaw(self._payload['structure']))

    @property
    def digest(self) -> str:
        return _digest(self._payload)

    def to_dict(self) -> dict[str, Any]:
        return _thaw(self._payload)

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    def population(self, population_id: str) -> Mapping[str, Any]:
        for p in self.populations:
            if p['population_id'] == population_id:
                return p
        _error(f'unknown population {population_id!r}')

    def population_source(self, population_id: str) -> StructuredObject:
        """Explicit single-population view for existing SU/HIA estimators."""
        return _project(self._payload, self.population(population_id))

    def binding_plan(self, population_id: str) -> ObservationBindingPlan:
        p = self.population(population_id)
        return ObservationBindingPlan(source_digest=source_sha256(self.population_source(population_id)),
            observation_unit=p['observation_unit'],
            variables=tuple(VariableBinding.from_dict(_thaw(b)) for b in p['bindings']))

    def child_support(self, population_id: str, parent_record_id: str) -> dict[str, Any]:
        """Observed count is a lower bound unless coverage is declared complete."""
        p = self.population(population_id)
        rel = p['parent']
        if rel is None:
            _error('child support requires a child population')
        parent = self.population(rel['population_id'])
        if not any(r['observation_id'] == parent_record_id for r in parent['records']):
            _error('unknown parent record')
        count = sum(r['parent_record_id'] == parent_record_id for r in p['records'])
        coverage = p['coverage']['by_parent'].get(parent_record_id, p['coverage']['default'])
        return {'coverage': coverage, 'observed_count': count,
                'exact_count': count if coverage == 'complete' else None}
