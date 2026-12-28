"""STN-12 immutable source-bound network checkpoints and explicit branches."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.artifacts.discovery import ArtifactDiscoveryError, discover_internal_artifacts, resolve_internal_artifact
from ml_lab.artifacts.structured_test_checkpoints import (
    inspect_test_checkpoint, list_test_checkpoints, publish_test_checkpoint, restore_test_checkpoint,
)
from ml_lab.artifacts.workbench import state, update
from ml_lab.data.matrix_owner import MatrixSourceChanged, resolve_matrix_source

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"
NESTED = {"kind": "nested", "field": "children"}
SEQUENCE = {"kind": "sequence", "field": "children"}


class TestNetworkCheckpoints(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "tests.csv"
        self.path.write_bytes(FIXTURE.read_bytes())
        contract = patch("ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None))
        contract.start()
        self.addCleanup(contract.stop)
        snapshot = resolve_matrix_source(self.path, header_mode="present")
        self.source = snapshot["source"]
        self.column = snapshot["columns"][1]["id"]

    def publish(self, **kwargs):
        options = dict(source=self.source, column_id=self.column, rules=[NESTED],
                       header_mode="present", label="Nested")
        options.update(kwargs)
        return publish_test_checkpoint(self.root, self.path, **options)

    def test_branch_restore_discovery_and_no_binding_change(self):
        update(self.root, "workspace", "select", path=str(self.path))
        update(self.root, "workspace", "bind")
        before = state(self.root, "workspace")["selection"]
        first = self.publish()
        second = self.publish(parent_id=first["id"], rules=[NESTED, SEQUENCE], label="Both")
        third = self.publish(parent_id=first["id"], rules=[], label="No links")
        self.assertEqual(state(self.root, "workspace")["selection"], before)
        records = list_test_checkpoints(self.root, self.source, self.column)
        self.assertEqual({r["id"] for r in records}, {first["id"], second["id"], third["id"]})
        self.assertEqual([r["parent_id"] for r in records].count(first["id"]), 2)
        doc = restore_test_checkpoint(self.root, second["id"], expected_source=self.source,
                                      expected_column=self.column)
        self.assertEqual(doc["parent"]["id"], first["id"])
        self.assertEqual(doc["graph_id"], second["graph_id"])
        self.assertEqual(doc["summary"]["types"], 6)
        item, _ = inspect_test_checkpoint(self.root, first["path"])
        self.assertEqual(item.verification.status, "verified")
        found = discover_internal_artifacts(self.root, include_experiments=False)
        self.assertEqual(len([a for a in found.artifacts if a.authority == "structured_test_network"]), 3)
        resolved = resolve_internal_artifact(self.root, artifact_id=item.descriptor.artifact_id)
        self.assertEqual(resolved.descriptor.primary_path, first["path"])

    def test_reject_different_column_source_and_invalid_rules(self):
        first = self.publish()
        with self.assertRaises(ValueError):
            self.publish(parent_id=first["id"], column_id="unknown")
        with self.assertRaises(ValueError):
            self.publish(parent_id=first["id"], rules=[{"kind": "nested", "field": "missing"}])
        with self.assertRaises(ValueError):
            restore_test_checkpoint(self.root, first["id"], expected_column="other")
        other = self.root / "other.csv"
        other.write_bytes(self.path.read_bytes())
        source = resolve_matrix_source(other, header_mode="present")["source"]
        with self.assertRaises(ValueError):
            publish_test_checkpoint(self.root, other, source=source,
                column_id=self.column, rules=[NESTED], parent_id=first["id"], header_mode="present")

    def test_changed_source_and_tampered_parent(self):
        first = self.publish()
        child = self.publish(parent_id=first["id"])
        (self.root / first["path"]).write_text("{}")
        with self.assertRaises(ValueError):
            restore_test_checkpoint(self.root, child["id"])
        self.assertEqual(list_test_checkpoints(self.root, self.source, self.column), [])
        self.path.write_text("a,b\nx,y\n")
        with self.assertRaises(MatrixSourceChanged):
            self.publish()

    def test_replay_digest_and_boundary(self):
        first = self.publish()
        with patch("ml_lab.artifacts.structured_test_checkpoints._network_digest", return_value="sha256:" + "0"*64):
            with self.assertRaisesRegex(ValueError, "replay"):
                restore_test_checkpoint(self.root, first["id"])
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "outside.csv"
            path.write_bytes(self.path.read_bytes())
            with self.assertRaisesRegex(ArtifactDiscoveryError, "inside"):
                publish_test_checkpoint(self.root, path, source=self.source,
                    column_id=self.column, rules=[NESTED], header_mode="present")


if __name__ == "__main__":
    unittest.main()
