"""IAW-01 descriptor invariants: no catalog mutation, no source I/O."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ml_lab.artifacts import (
    ARTIFACT_SCHEMA, ArtifactContractError, ArtifactFile, ArtifactVerification,
    InternalArtifactDescriptor,
)


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def collection(prefix="analysis/data/xml_collection.csv"):
    return InternalArtifactDescriptor(
        kind="xml_collection",
        producer_schema="ml-lab.xml-collection-materialization@1",
        primary_path=prefix + ".collection.json",
        files=(
            ArtifactFile("manifest", prefix + ".collection.json", SHA_A, 300),
            ArtifactFile("main_dataset", prefix, SHA_B, 400),
            ArtifactFile("child_dataset", prefix.replace(".csv", "__children.csv"), SHA_C, 60),
            ArtifactFile("provenance", prefix + ".provenance.json", SHA_C, 200),
        ),
        observation_kind="aligned_records",
        lineage_state="recorded_unverified",
        lineage_event_id="event:sha256:" + SHA_C,
    )


def test_claimed_xml_collection_is_one_logical_artifact_with_four_files():
    artifact = collection()
    doc = artifact.to_dict()
    assert doc["schema"] == ARTIFACT_SCHEMA
    assert doc["origin"] == "ml_lab_generated"
    assert doc["observation_kind"] == "aligned_records"
    assert doc["lineage"]["state"] == "recorded_unverified"
    assert doc["artifact_id"].startswith("internal:sha256:")
    assert [item["role"] for item in doc["files"]] == [
        "manifest", "main_dataset", "child_dataset", "provenance",
    ]
    assert InternalArtifactDescriptor.from_json(artifact.to_json()) == artifact


def test_content_identity_survives_project_relocation_but_change_mints_new_id():
    first = collection("analysis/data/xml_collection.csv")
    relocated = collection("archive/2026/xml_collection.csv")
    assert first.artifact_id == relocated.artifact_id
    altered = replace(first, files=(replace(first.files[0], sha256=SHA_B), *first.files[1:]))
    assert altered.artifact_id != first.artifact_id


def test_descriptors_cannot_claim_verified_bytes_or_fake_identity():
    first = collection()
    doc = first.to_dict()
    doc["artifact_id"] = "internal:sha256:" + SHA_C
    with pytest.raises(ArtifactContractError, match="identity"):
        InternalArtifactDescriptor.from_dict(doc)
    doc = first.to_dict()
    doc["verification_status"] = "verified"
    with pytest.raises(ArtifactContractError, match="unrecognized"):
        InternalArtifactDescriptor.from_dict(doc)
    assert ArtifactVerification(first.artifact_id).status == "unverified"


@pytest.mark.parametrize("bad", [
    "../analysis/data/x.json", "/tmp/x.json", "C:/other/x.json", "a/../../x.json",
    "./data/x.json", "a//b.json", "a\\b.json", "", "a/./x.json",
])
def test_file_paths_must_be_normalized_project_relative(bad):
    with pytest.raises(ArtifactContractError, match="path"):
        ArtifactFile("manifest", bad, SHA_A, 1)


@pytest.mark.parametrize("sha", ["A" * 64, "f" * 63, "z" * 64, "sha256:" + SHA_A, ""])
def test_invalid_sha256_is_rejected(sha):
    with pytest.raises(ArtifactContractError, match="SHA-256"):
        ArtifactFile("manifest", "a.json", sha, 1)


@pytest.mark.parametrize("size", [True, -1, 1.5, "4"])
def test_bad_size_is_rejected(size):
    with pytest.raises(ArtifactContractError, match="size"):
        ArtifactFile("manifest", "a.json", SHA_A, size)


def test_xml_collection_requires_exact_schema_main_table_and_real_manifest():
    first = collection()
    with pytest.raises(ArtifactContractError, match="materialization schema"):
        replace(first, producer_schema="ml-lab.xml-collection-checkpoint@1")
    with pytest.raises(ArtifactContractError, match="main dataset"):
        replace(first, files=tuple(f for f in first.files if f.role != "main_dataset"))
    with pytest.raises(ArtifactContractError, match="collection manifest"):
        replace(first, primary_path="analysis/data/xml_collection.csv")


def test_rejects_duplicated_roles_paths_and_unvalidated_provenance():
    first = collection()
    with pytest.raises(ArtifactContractError, match="unique"):
        replace(first, files=first.files + (first.files[0],))
    with pytest.raises(ArtifactContractError, match="event ID"):
        replace(first, lineage_event_id=None)
    with pytest.raises(ArtifactContractError, match="event ID"):
        replace(first, lineage_state="descriptive")
    with pytest.raises(ArtifactContractError, match="event ID"):
        replace(first, files=tuple(f for f in first.files if f.role != "provenance"))


def test_origin_is_explicitly_internal_and_external_will_need_its_own_contract():
    doc = collection().to_dict()
    doc["origin"] = "user_supplied_external"
    with pytest.raises(ArtifactContractError, match="origin"):
        InternalArtifactDescriptor.from_dict(doc)


def test_unsupported_version_unknown_fields_and_duplicate_json_keys_fail():
    data = collection().to_dict()
    data["schema"] = "ml-lab.internal-artifact-descriptor@2"
    with pytest.raises(ArtifactContractError, match="schema"):
        InternalArtifactDescriptor.from_dict(data)
    text = collection().to_json()
    bad = text.replace('"origin":"ml_lab_generated"', '"origin":"ml_lab_generated","origin":"ml_lab_generated"')
    with pytest.raises(ArtifactContractError, match="duplicate"):
        InternalArtifactDescriptor.from_json(bad)
    assert json.loads(text)["kind"] == "xml_collection"


def test_verification_result_is_separate_from_metadata_description():
    first = collection()
    status = ArtifactVerification(first.artifact_id, "changed", problems=("main table digest differs",))
    assert status.to_dict()["status"] == "changed"
    with pytest.raises(ArtifactContractError, match="cannot be verified"):
        ArtifactVerification(first.artifact_id, "changed", authoritative_lineage_verified=True)
    with pytest.raises(ArtifactContractError, match="unsupported verification"):
        ArtifactVerification(first.artifact_id, "not_required")
    assert "verification" not in first.to_dict()


def test_descriptor_does_not_access_filesystem_or_initialize_sqlite(tmp_path):
    # The descriptor may refer to files that do not yet exist. IAW-02 owns
    # discovery and content verification; IAW-03 owns publication indexing.
    doc = collection("analysis/data/xml_collection.csv").to_dict()
    assert doc["primary_path"] == "analysis/data/xml_collection.csv.collection.json"
    assert list(tmp_path.iterdir()) == []


def test_experiment_result_reference_keeps_existing_run_registry_separate():
    descriptor = InternalArtifactDescriptor(
        kind="experiment_output", producer_schema="ml-lab.experiment-result@1",
        primary_path="analysis/experiments/run-17/result.json",
        files=(ArtifactFile("report", "analysis/experiments/run-17/result.json", SHA_B, 21),),
        observation_kind="result_only", source_artifact_ids=("legacy-run-artifact-42",),
        lineage_state="descriptive",
    )
    assert descriptor.artifact_id.startswith("internal:sha256:")
    assert descriptor.to_dict()["lineage"]["source_artifact_ids"] == ["legacy-run-artifact-42"]
    assert InternalArtifactDescriptor.from_dict(descriptor.to_dict()) == descriptor


def test_typed_xml_preview_is_not_misclassified_as_observation_dataset():
    descriptor = InternalArtifactDescriptor(
        kind="xml_typed_preview", producer_schema="ml-lab.xml-typed-preview-snapshot@1",
        primary_path="artifacts/xml_typed_previews/" + SHA_A + ".json",
        files=(ArtifactFile("manifest", "artifacts/xml_typed_previews/" + SHA_A + ".json", SHA_A, 90),),
        observation_kind="structural_only",
    )
    assert descriptor.to_dict()["observation_kind"] == "structural_only"
    assert descriptor.to_dict()["lineage"]["state"] == "unrecorded"


def test_unverified_status_cannot_claim_provenance_verification():
    with pytest.raises(ArtifactContractError, match="cannot be verified"):
        ArtifactVerification("internal:sha256:" + SHA_A, authoritative_lineage_verified=True)
    with pytest.raises(ArtifactContractError, match="checked member"):
        ArtifactVerification("internal:sha256:" + SHA_A, status="verified")
