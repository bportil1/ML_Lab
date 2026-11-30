"""IAW-02: actual producer artifacts, immutable discovery and secure validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

from ml_lab.artifacts import ArtifactDiscoveryError, discover_internal_artifacts, resolve_internal_artifact
from ml_lab.data.xml_collection import inventory_xml_collection
from ml_lab.data.xml_collection_export import materialize_xml_collection
from ml_lab.data.xml_collection_recipe import build_xml_collection_recipe
from ml_lab.data.xml_similarity import compare_xml_collection
from ml_lab.data.xml_typed_artifacts import persist_typed_preview
from ml_lab.data.xml_typed_records import preview_typed_xml_records
from ml_lab.data.xml_typed_materialize import materialize_typed_xml_records
from ml_lab.data.xml_typed_representation import build_typed_recipe
from ml_lab.data.xml_ingest import inspect_xml_structure


def make_collection(project: Path, *, child: bool = False) -> Path:
    source_root = project / "input_xml"
    source_root.mkdir(parents=True, exist_ok=True)
    (source_root / "a.xml").write_text('<rows><item><name>A</name><tag>blue</tag><tag>red</tag></item></rows>')
    (source_root / "b.xml").write_text('<rows><item><name>B</name></item></rows>')
    report = compare_xml_collection(inventory_xml_collection(source_root))
    inventory = inventory_xml_collection(source_root)
    recipe = build_xml_collection_recipe(
        inventory, report, ["a.xml", "b.xml"], "/rows/item",
        ["text:/rows/item/name", "text:/rows/item/tag"],
        rules=[{"branch_canonical_path": "/rows/item/tag",
                "strategy": "separate_table" if child else "join",
                "separate_table_name": "tags" if child else "",
                "join_delimiter": "|"}],
        allow_missing_fields=True, acknowledge_variants=True,
    )
    assert recipe["status"] == "ready_for_collection_preview"
    output = project / "analysis" / "data" / "xml_collection.csv"
    materialize_xml_collection(recipe, output, confirm=True)
    return output


def one_collection(project):
    entries = [item for item in discover_internal_artifacts(project).artifacts
               if item.descriptor.kind == "xml_collection"]
    assert len(entries) == 1
    return entries[0]


def test_collection_discovered_as_single_logical_artifact_with_all_members(tmp_path):
    output = make_collection(tmp_path, child=True)
    original = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    report = discover_internal_artifacts(tmp_path)
    assert not report.issues
    artifact = one_collection(tmp_path)
    assert artifact.descriptor.primary_path == "analysis/data/xml_collection.csv.collection.json"
    assert artifact.descriptor.observation_kind == "aligned_records"
    assert [f.role for f in artifact.descriptor.files] == [
        "manifest", "main_dataset", "child_dataset", "provenance",
    ]
    assert artifact.verification.status == "verified"
    assert artifact.verification.authoritative_lineage_verified
    assert artifact.descriptor.lineage_state == "recorded_unverified"
    assert artifact.descriptor.artifact_id == one_collection(tmp_path).descriptor.artifact_id
    assert report.to_dict()["schema"] == "ml-lab.internal-artifact-discovery@1"
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == original
    assert not (tmp_path / "analysis/ml_lab/experiments.sqlite3").exists()
    assert output.read_text().startswith("__source_file")


def test_changed_and_missing_tables_are_reported_not_hidden(tmp_path):
    output = make_collection(tmp_path, child=True)
    output.write_text(output.read_text().replace("A", "Z"))
    first = one_collection(tmp_path)
    assert first.verification.status == "changed"
    assert "SHA-256" in " ".join(first.verification.problems)
    assert not first.verification.authoritative_lineage_verified
    (tmp_path / "analysis/data/xml_collection__tags.csv").unlink()
    second = one_collection(tmp_path)
    assert second.verification.status == "missing"
    assert "child_dataset" in " ".join(second.verification.problems)


def test_moved_collection_keeps_content_id_but_does_not_claim_source_verification(tmp_path):
    source_project = tmp_path / "old"
    source_project.mkdir()
    make_collection(source_project)
    first = one_collection(source_project)
    target = tmp_path / "new"
    shutil.move(str(source_project), str(target))
    result = one_collection(target)
    assert result.descriptor.artifact_id == first.descriptor.artifact_id
    assert result.verification.status == "verified"
    assert not result.verification.authoritative_lineage_verified


def test_provenance_event_mismatch_fails_verification(tmp_path):
    make_collection(tmp_path)
    event = tmp_path / "analysis/data/xml_collection.csv.provenance.json"
    doc = json.loads(event.read_text())
    doc["recipe"]["sha256"] = "f" * 64
    event.write_text(json.dumps(doc))
    result = one_collection(tmp_path)
    assert result.verification.status == "changed"
    assert not result.verification.authoritative_lineage_verified


def test_symlinked_table_is_never_followed(tmp_path):
    output = make_collection(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "-outside.csv")
    outside.write_text(output.read_text())
    output.unlink()
    output.symlink_to(outside)
    try:
        report = discover_internal_artifacts(tmp_path)
        assert not [a for a in report.artifacts if a.descriptor.kind == "xml_collection"]
        assert any(item.status == "unsafe" for item in report.issues)
    finally:
        outside.unlink(missing_ok=True)


def test_checkpoint_and_arbitrary_json_are_never_artifacts(tmp_path):
    data = tmp_path / "analysis/data"
    data.mkdir(parents=True)
    (data / "out.csv.collection.checkpoint.json").write_text('{"schema":"ml-lab.xml-collection-checkpoint@1"}')
    (data / "random.json").write_text("{}")
    report = discover_internal_artifacts(tmp_path)
    assert not report.artifacts and not report.issues


def test_typed_xml_preview_and_complete_records_detected_as_structural_only(tmp_path):
    xml = tmp_path / "source.xml"
    xml.write_text("<doc><record><value>1</value></record><record><value>2</value></record></doc>")
    structure = inspect_xml_structure(xml)
    record_root = next(p.canonical_path for p in structure.element_profiles if p.local_name == "record")
    value_path = next(p.canonical_path for p in structure.element_profiles if p.local_name == "value")
    recipe = build_typed_recipe(record_root_canonical_path=record_root, variables={value_path: "scalar"})
    preview = preview_typed_xml_records(xml, structure, recipe)
    persist_typed_preview(tmp_path, preview, recipe=recipe)
    full = materialize_typed_xml_records(tmp_path, xml, structure, recipe)
    discovered = discover_internal_artifacts(tmp_path)
    assert not discovered.issues
    assert {item.descriptor.kind for item in discovered.artifacts} == {
        "xml_typed_preview", "xml_typed_materialization",
    }
    assert all(item.descriptor.observation_kind == "structural_only" for item in discovered.artifacts)
    assert all(item.verification.status == "verified" for item in discovered.artifacts)
    record_path = tmp_path / full["relative_records_path"]
    record_path.write_text("{}\n")
    updated = discover_internal_artifacts(tmp_path)
    bad = next(item for item in updated.artifacts if item.descriptor.kind == "xml_typed_materialization")
    assert bad.verification.status == "changed"


def test_preview_content_hash_corruption_not_confused_with_valid_artifact(tmp_path):
    base = tmp_path / "artifacts/xml_typed_previews"
    base.mkdir(parents=True)
    name = "a" * 64 + ".json"
    (base / name).write_text(json.dumps({"schema": "ml-lab.xml-typed-preview-snapshot@1", "scope": "bounded_snapshot", "registered_dataset": False, "preview": {}}))
    result = discover_internal_artifacts(tmp_path)
    assert len(result.artifacts) == 1
    assert result.artifacts[0].verification.status in {"changed", "incomplete"}


def test_unregistered_experiment_database_is_not_created(tmp_path):
    assert not (tmp_path / "analysis/ml_lab").exists()
    assert discover_internal_artifacts(tmp_path).artifacts == ()
    assert not (tmp_path / "analysis/ml_lab").exists()


def test_existing_experiment_registry_is_read_without_migration(tmp_path):
    from ml_lab.experiments.store import ExperimentStore

    store = ExperimentStore(tmp_path)
    # This fixture uses only the existing public API, not the discovery API.
    experiment = store.create_experiment("IAW read-only")
    run = store.create_run(experiment["experiment_id"])
    out = tmp_path / "analysis" / "run.json"
    out.write_text('{"answer":42}')
    record = store.artifacts.register(run["run_id"], out, role="output", kind="analysis")
    db = tmp_path / "analysis/ml_lab/experiments.sqlite3"
    before = (db.stat().st_mtime_ns, db.read_bytes())
    result = discover_internal_artifacts(tmp_path)
    matches = [x for x in result.artifacts if x.descriptor.kind == "experiment_output"]
    assert len(matches) == 1
    assert matches[0].verification.status == "verified"
    assert matches[0].descriptor.source_artifact_ids == ()
    assert db.stat().st_mtime_ns == before[0] and db.read_bytes() == before[1]
    assert record["artifact_id"]


def test_resolver_uses_stable_id_or_exact_relative_path(tmp_path):
    make_collection(tmp_path)
    entry = one_collection(tmp_path)
    assert resolve_internal_artifact(tmp_path, artifact_id=entry.descriptor.artifact_id) == entry
    assert resolve_internal_artifact(tmp_path, primary_path=entry.descriptor.primary_path) == entry
    for kwargs in ({}, {"artifact_id": entry.descriptor.artifact_id, "primary_path": entry.descriptor.primary_path},
                   {"primary_path": "../outside.json"}, {"artifact_id": "x"},
                   {"primary_path": "analysis/data/not_published.json"}):
        with pytest.raises(ArtifactDiscoveryError):
            resolve_internal_artifact(tmp_path, **kwargs)


def test_duplicate_content_identity_requires_explicit_location(tmp_path):
    make_collection(tmp_path)
    entry = one_collection(tmp_path)
    src = tmp_path / entry.descriptor.primary_path
    other = tmp_path / "outputs" / src.name
    other.parent.mkdir()
    other.write_bytes(src.read_bytes())
    with pytest.raises(ArtifactDiscoveryError, match="ambiguous"):
        resolve_internal_artifact(tmp_path, artifact_id=entry.descriptor.artifact_id)
    assert resolve_internal_artifact(tmp_path, primary_path=entry.descriptor.primary_path) == entry


def test_collection_manifest_invalid_schema_is_unsupported(tmp_path):
    make_collection(tmp_path)
    manifest = tmp_path / "analysis/data/xml_collection.csv.collection.json"
    doc = json.loads(manifest.read_text())
    doc["schema"] = "ml-lab.xml-collection-materialization@2"
    manifest.write_text(json.dumps(doc))
    result = discover_internal_artifacts(tmp_path)
    assert not result.artifacts
    assert len(result.issues) == 1
    assert result.issues[0].status == "unsupported"


def test_unsafe_symlinked_discovery_root_is_not_followed(tmp_path):
    external = tmp_path.parent / (tmp_path.name + "-outside")
    external.mkdir()
    (tmp_path / "analysis").symlink_to(external, target_is_directory=True)
    try:
        report = discover_internal_artifacts(tmp_path)
        assert not report.artifacts
        assert report.issues[0].status == "unsafe"
    finally:
        (tmp_path / "analysis").unlink()
        external.rmdir()


def test_collection_manifest_cannot_claim_different_source_evidence(tmp_path):
    make_collection(tmp_path)
    path = tmp_path / "analysis/data/xml_collection.csv.collection.json"
    doc = json.loads(path.read_text())
    doc["sources"][0]["output_row_count"] += 1
    path.write_text(json.dumps(doc))
    result = one_collection(tmp_path)
    assert result.verification.status == "changed"
    assert any("source evidence" in problem for problem in result.verification.problems)
