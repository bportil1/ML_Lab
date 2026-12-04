"""Population-specific projections and explicit local related-table intake."""
import csv
import hashlib
import io
import json
import os
import stat

from ml_lab.structured import HierarchicalDataset, StructuredObject, StructuredContractError, VariableBinding, source_sha256, bind_observations
from ml_lab.structured.contracts import CONTRACT_SCHEMA
from ml_lab.structured.relational import RELATIONAL_SCHEMA
from ml_lab.artifacts.discovery import _root, _project_file
from ml_lab.structured.branch_uncertainty import binding_sha256

RELATED_SCHEMA = 'ml-lab.related-delimited-tables@1'
EXTERNAL_KIND = 'related_population:'
INTERNAL_KIND = 'internal_xml_population:'


def _fail(message):
    raise StructuredContractError(message)


def _token(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def read_related_tables(root, descriptor, *, descriptor_path, descriptor_sha256, max_source_bytes=None):
    """Explicit table/key declarations; never guess keys from matching names.

    Blank measured fields are empty strings; blank keys are invalid. Coverage
    is unknown (no producer certificate). Table containment is declared, not
    recovered native XML ancestry. All table bytes are revision-pinned.
    """
    if set(descriptor) != {'schema', 'tables'} or descriptor['schema'] != RELATED_SCHEMA or not isinstance(descriptor['tables'], list) or not descriptor['tables']:
        _fail('Invalid related-table descriptor.')
    project = _root(root)
    nodes, edges, populations = [], [], []
    names, paths = set(), set()
    for table in descriptor['tables']:
        if not isinstance(table, dict) or set(table) != {'name', 'path', 'record_key', 'parent', 'variables'}:
            _fail('Each table requires name, path, record_key, parent and variables.')
        pid, path, key, parent, variables = (table[k] for k in ('name','path','record_key','parent','variables'))
        if not all(isinstance(v, str) and v.strip() for v in (pid,path,key)) or pid in names or path in paths:
            _fail('Table names and project-relative paths must be unique.')
        names.add(pid); paths.add(path)
        if parent is not None and (not isinstance(parent, dict) or set(parent) != {'table','key'} or not all(isinstance(v,str) and v.strip() for v in parent.values())):
            _fail('Declare an exact parent table and child foreign-key column.')
        if not isinstance(variables, list) or any(not isinstance(v,str) or not v.strip() for v in variables) or len(variables) != len(set(variables)):
            _fail('Declare unique exact measured columns.')
        if key in variables or (parent and parent['key'] in variables):
            _fail('Record and foreign keys cannot be measured columns.')
        local = _project_file(project, path)
        companion = local.with_name(local.name + '.collection.json')
        if companion.exists() or companion.is_symlink():
            _fail('Use the XML collection manifest, not a generic related-table descriptor, for a published XML main table.')
        if local.suffix.lower() not in ('.csv','.tsv'):
            _fail('Related tables must be CSV or TSV files.')
        with os.fdopen(os.open(local, os.O_RDONLY | getattr(os,'O_NOFOLLOW',0)), 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                _fail('Related table must be a regular file.')
            if max_source_bytes is not None and before.st_size > max_source_bytes:
                _fail('Related table exceeds configured source size policy.')
            raw = stream.read()
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(raw) != before.st_size:
            _fail('Related table changed during intake.')
        try:
            reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), delimiter='\t' if local.suffix.lower()=='.tsv' else ',')
            headers = reader.fieldnames or []
            needed = {key,*variables,*([parent['key']] if parent else [])}
            if len(headers)!=len(set(headers)) or not needed <= set(headers):
                _fail('Missing or ambiguous declared column in ' + pid)
            records = []
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    _fail('Malformed related-table row in ' + pid)
                records.append({'observation_id':row[key], 'parent_record_id':row[parent['key']] if parent else None,
                    'values': {v:{'status':'empty' if row[v]=='' else 'present','value':row[v]} for v in variables},
                    'source_ref':{'table':path}})
        except (UnicodeError,csv.Error) as exc:
            raise StructuredContractError('Invalid related table: '+pid) from exc
        anchor = 'table:'+_token(pid)
        nodes.append({'id':anchor,'kind':'declared_table','label':pid,'attributes':{'path':path}})
        bindings = []
        for v in variables:
            node = 'column:'+_token(pid,v)
            nodes.append({'id':node,'kind':'column','label':v,'attributes':{'column':v}})
            edges.append({'id':'edge:'+_token(anchor,node),'kind':'has_column','source_id':anchor,'target_id':node})
            bindings.append(VariableBinding(v,(node,),'scalar_only').to_dict())
        if parent:
            parent_node='table:'+_token(parent['table'])
            edges.append({'id':'edge:'+_token(parent_node,anchor),'kind':'declared_containment','source_id':parent_node,'target_id':anchor})
        populations.append({'population_id':pid,'anchor_node_id':anchor,'observation_unit':'record','variables':variables,
            'bindings':bindings,'parent':{'population_id':parent['table'],'min_children':0,'max_children':None} if parent else None,
            'coverage':{'default':'unknown','by_parent':{}},'records':records,
            'provenance':{'table_path':path,'table_sha256':hashlib.sha256(raw).hexdigest(),'key':key,'parent_key':parent['key'] if parent else None}})
    structure = StructuredObject.from_dict({'schema':CONTRACT_SCHEMA,'topology':{'kind':'forest'},'nodes':nodes,'edges':edges,
        'observations':[],'observation_unit':'record','provenance':{'origin':'explicit_related_table_declarations'}})
    return HierarchicalDataset.from_dict({'schema':RELATIONAL_SCHEMA,'structure':structure.to_dict(),'populations':populations,
        'provenance':{'origin':'explicit_related_tables','descriptor_path':descriptor_path,'descriptor_sha256':descriptor_sha256,'row_independence_verified':False}})


def population_view(dataset, path, kind, *, population=None, revision=None, publication=None, file_sha=None, include_dataset=False):
    if not dataset.populations:
        _fail('No observation populations are declared.')
    population = population if population is not None else next((p['population_id'] for p in dataset.populations if p['parent'] is None), dataset.populations[0]['population_id'])
    p = dataset.population(population)
    if p['variables']:
        source = dataset.population_source(population)
    else:
        # Preserve topology and occurrence counts even when no scalar variables
        # can be projected. Never manufacture a dummy statistical variable.
        raw = dataset.structure.to_dict()
        raw.pop('object_id'); raw['topology'].pop('capabilities')
        raw['provenance']['relational_projection'] = {'dataset_digest':dataset.digest,'population_id':population,'row_independence_verified':False}
        source = StructuredObject.from_dict(raw)
    pin = _token('relational-view@1',dataset.digest,population,source_sha256(source),path,file_sha)
    if revision is not None and pin != revision:
        _fail('Relational publication or selected population changed; reopen the source.')
    mappings = [{'node_id':n,'variable_id':b['variable_id']} for b in p['bindings'] for n in b['node_ids'] if len(b['node_ids'])==1 and not b['merged_sources']]
    summary = [{'id':item['population_id'],'parent':item['parent']['population_id'] if item['parent'] else None,
                'anchor':item['anchor_node_id'],'records':len(item['records']),'variables':list(item['variables']),
                'observation_unit':item['observation_unit'],
                'bindings':[{'variable_id':b['variable_id'],'node_ids':list(b['node_ids']),
                             'merged_sources':b['merged_sources']} for b in item['bindings']],
                'coverage':item['coverage']['default'],'table_path':item['provenance'].get('table_path'),
                'excluded_columns':list(item['provenance'].get('excluded_columns',()))} for item in dataset.populations]
    meta = {'path':path,'kind':kind,'detected_adapter':'hierarchical_dataset','sha256':pin,'source_file_sha256':file_sha,
            'object_id':source.object_id,'topology':source.topology['kind'],'nodes':len(source.nodes),'edges':len(source.edges),
            'rows':len(source.observations),'variables':list(p['variables']),'capabilities':sorted(source.capabilities),
            'verified_mappings':mappings,'mapping_origin':'verified_xml_lineage' if publication else 'explicit_population_bindings','population_id':population,'populations':summary,'dataset_digest':dataset.digest,
            'warnings':['Single-population inspectors use only the selected population. Linked information requires explicit ancestry and weighting; row independence is not inferred.'], 'losses':[]}
    if publication is not None:
        binding = bind_observations(source,dataset.binding_plan(population)) if p['bindings'] and source.observations else None
        meta['internal_publication'] = dict(publication, status='relational_population', aligned_rows=len(source.observations),
            binding_digest=binding_sha256(binding) if binding else None, source_digest=source_sha256(source),
            population_id=population, dataset_digest=dataset.digest,
            child_tables=[{'table_path':item['table_path'],'table_name':item['id'],'row_count':item['records'],
                           'joined_to_main':False} for item in summary if item['parent'] is not None])
    if include_dataset:
        # Private in-process reference; normal view metadata stays JSON-safe.
        meta['_hierarchical_dataset'] = dataset
    return source,meta
