#!/usr/bin/env python3
"""Run a synthetic, offline internal-artifact lifecycle and measure its stages.

Run with PYTHONPATH=src. Only temporary synthetic projects are written. Output
is JSON on stdout; redirect explicitly to retain a baseline. No browser or PAH
host is started; hosted acceptance is documented separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter
import tracemalloc

from ml_lab import __version__
from ml_lab.artifacts import (discover_internal_artifacts, inspect_artifact_lifecycle,
                              resolve_internal_artifact)
from ml_lab.artifacts.analysis_publication import publish_analysis, inspect_analysis_publication
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_collection_scale import materialize_xml_collection_scaled
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.structured import atomic_node_statistics, source_sha256
from ml_lab.ui.internal_artifact_selection import read_internal_xml, enforce_verified_mappings

MANIFEST = 'analysis/data/xml_collection.csv.collection.json'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_workload(project: Path, *, sources: int, records: int, trace_memory=False):
    if sources < 4 or records < 1:
        raise ValueError('at least four sources and one record per source are required')
    stages = {}

    def measured(name, fn):
        start = perf_counter()
        result = fn()
        stages[name] = perf_counter() - start
        return result

    def fixture():
        inputs = project / 'inputs'; inputs.mkdir(parents=True)
        for i in range(sources):
            with (inputs / f'source{i}.xml').open('w', encoding='utf-8') as stream:
                stream.write('<records>')
                for j in range(records):
                    quantity = '' if i % 4 == 3 else f'<metrics><quantity>{j % 7}</quantity></metrics>'
                    stream.write(f'<record code="{i}-{j}"><name>N{j % 5}</name>{quantity}'
                                 '<tag>x</tag><tag>y</tag></record>')
                stream.write('</records>')
        (inputs / 'unrelated.xml').write_text('<unrelated><different/></unrelated>', encoding='utf-8')
        return inputs

    def snapshot(paths):
        return {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    if trace_memory:
        if tracemalloc.is_tracing():
            raise RuntimeError('memory tracing already active')
        tracemalloc.start()
    try:
        inputs = measured('fixture', fixture)
        inventory = measured('inventory', lambda: inventory_xml_collection(inputs))
        comparison = measured('structure_comparison', lambda: compare_xml_collection(inventory))
        recipe = measured('recipe', lambda: build_xml_collection_recipe(
            inventory, comparison, [f'source{i}.xml' for i in range(sources)], '/records/record',
            ['attribute:/records/record@code', 'text:/records/record/name',
             'text:/records/record/metrics/quantity', 'text:/records/record/tag'],
            acknowledge_variants=True, allow_missing_fields=True,
            rules=[{'branch_canonical_path': '/records/record/tag', 'strategy': 'separate_table',
                    'separate_table_name': 'tags'}]))
        require(recipe['status'] == 'ready_for_collection_preview', 'recipe not ready')
        table = project / 'analysis/data/xml_collection.csv'; table.parent.mkdir(parents=True)
        measured('materialization', lambda: materialize_xml_collection_scaled(
            recipe, table, confirm=True, artifact_project_root=project))
        item = measured('resolve', lambda: resolve_internal_artifact(project, primary_path=MANIFEST))
        require(item.verification.status == 'verified', 'publication not verified')
        original = snapshot(p for p in project.rglob('*') if p.is_file())
        discovery = measured('discovery', lambda: discover_internal_artifacts(project))
        require(any(x.descriptor.artifact_id == item.descriptor.artifact_id for x in discovery.artifacts), 'not discoverable')
        source, meta = measured('handoff', lambda: read_internal_xml(project, MANIFEST, artifact_id=item.descriptor.artifact_id))
        require(meta['rows'] == sources * records, 'incomplete main observations')
        require(meta['topology'] == 'tree', 'original hierarchy lost')
        require(not source.provenance['row_independence_verified'], 'unsupported independence claim')
        bridge = meta['internal_publication']
        require(bridge['child_tables'] and bridge['child_tables'][0]['row_count'] == 2 * sources * records,
                'child population lost')
        require(not bridge['child_tables'][0]['joined_to_main'], 'child population silently joined')
        missing = sum(row['values']['metrics/quantity']['status'] == 'missing' for row in source.observations)
        require(missing == (sources // 4) * records, 'missing observations lost')
        config = dict(source_revision='sha256:' + meta['sha256'], node_id='/records/record/name',
                      variable_id='name', occurrence_policy='preserve', bins=None, min_samples=2)
        enforce_verified_mappings(meta, config)
        report = measured('analysis', lambda: atomic_node_statistics(source,
                         **{k: v for k, v in config.items() if k != 'source_revision'}))
        result = measured('publish', lambda: publish_analysis(project, source=source, metadata=meta,
                          configuration=config, report=report))
        path = result['descriptor']['primary_path']
        saved, doc, lineage = measured('reopen_result', lambda: inspect_analysis_publication(project, path))
        require(saved.verification.status == 'verified' and lineage == 'publication_matches', 'saved result not verified')
        require(doc['report'] == report and doc['configuration'] == config, 'report/config changed')
        require(doc['source']['source_digest'] == source_sha256(source), 'source digest changed')
        fresh, _ = measured('reopen_source', lambda: read_internal_xml(project, MANIFEST, meta['sha256']))
        require(source_sha256(fresh) == source_sha256(source), 'source reopening changed')
        lifecycle = measured('lifecycle', lambda: inspect_artifact_lifecycle(project, previous=item.descriptor))
        require(lifecycle['recovery']['status'] == 'unchanged', 'unexpected recovery status')
        require(original == snapshot(project / p for p in original), 'existing producer bytes modified')
        byte_count = sum(p.stat().st_size for p in project.rglob('*') if p.is_file())
        peak = tracemalloc.get_traced_memory()[1] if trace_memory else None
        return {'sources_selected': sources, 'unrelated_sources': 1, 'main_rows': meta['rows'],
                'child_rows': bridge['child_tables'][0]['row_count'], 'missing_rows': missing,
                'nodes': meta['nodes'], 'edges': meta['edges'], 'project_file_bytes': byte_count,
                'stage_seconds': stages, 'python_traced_peak_bytes': peak,
                'source_preserved': True, 'publication_reopened': True,
                'browser_verified': False}
    finally:
        if trace_memory:
            tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=int, default=12)
    parser.add_argument('--records-per-source', type=int, default=200)
    parser.add_argument('--trace-memory', action='store_true', help='Python allocation tracing; adds measurement overhead')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ml-lab-iaw12-') as directory:
        root = Path(directory)
        results = [run_workload(root / 'small', sources=4, records=1, trace_memory=args.trace_memory),
                   run_workload(root / 'large', sources=args.sources, records=args.records_per_source,
                                trace_memory=args.trace_memory)]
    print(json.dumps({'schema': 'ml-lab.iaw12-acceptance@1', 'ml_lab': __version__,
                      'python': platform.python_version(), 'workloads': results,
                      'live_host_acceptance': 'not_run'}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
