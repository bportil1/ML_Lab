"""UX-ML-17 acceptance for transformation lineage in the Artifact Workbench."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from ml_lab.artifacts.workbench import record_transform_result, state, update
from ml_lab.experiments import ExperimentStore


class TransformHistoryAcceptance(unittest.TestCase):
    def test_existing_checkpoint_schema_migrates_without_rewriting_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "saved.csv"
            source.write_text("x\n1\n", encoding="utf-8")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            store = ExperimentStore(root)
            with store._connection(write=True) as db:
                db.execute("""CREATE TABLE mlwb_checkpoints (
                    id TEXT PRIMARY KEY, parent_id TEXT, path TEXT NOT NULL,
                    sha256 TEXT NOT NULL, label TEXT NOT NULL, created_at TEXT NOT NULL)""")
                db.execute("INSERT INTO mlwb_checkpoints VALUES (?,?,?,?,?,?)",
                           ("older", None, "saved.csv", digest, "Old checkpoint", "2026-12-27"))

            checkpoint = state(root, "migration-instance")["checkpoints"][0]
            self.assertEqual(checkpoint["id"], "older")
            self.assertEqual(checkpoint["operation_kind"], "checkpoint")
            self.assertIsNone(checkpoint["operation_json"])

    def test_transform_history_branches_without_rebinding_file_or_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.csv"
            output = root / "cleaned.csv"
            source.write_text("name\n A \n", encoding="utf-8")
            output.write_text("name\nA\n", encoding="utf-8")
            instance = "history-instance"

            update(root, instance, "select", path="source.csv")
            update(root, instance, "bind")
            update(root, instance, "checkpoint", label="Imported")
            baseline = next(item for item in state(root, instance)["checkpoints"]
                            if item["label"] == "Imported")
            update(root, instance, "select", checkpoint_id=baseline["id"])
            update(root, instance, "bind")
            checkpoint_input = root / baseline["path"]

            result = record_transform_result(
                root, instance, input_path=str(checkpoint_input), output_path=str(output),
                recipe={"name": "Clean labels"},
                operations=[{"type": "clean_strings", "affected_rows": 1}],
                summary={"rows_before": 1, "rows_after": 1},
                manifest_path=str(root / "cleaned.csv.manifest.json"),
            )
            operation = next(item for item in result["checkpoints"]
                             if item["operation_kind"] == "tabular_transform")

            self.assertEqual(operation["parent_id"], baseline["id"])
            self.assertEqual(operation["input_path"], baseline["path"])
            self.assertEqual(operation["path"], "cleaned.csv")
            self.assertEqual(json.loads(operation["operation_json"])["operations"][0]["type"],
                             "clean_strings")
            self.assertEqual(result["selection"]["selected_path"], baseline["path"])
            self.assertEqual(result["selection"]["input_path"], baseline["path"])
            selected = update(root, instance, "select", checkpoint_id=operation["id"])
            self.assertEqual([item["label"] for item in selected["history"]],
                             ["Imported", operation["label"]])

            output.write_text("name\nchanged\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                update(root, instance, "select", checkpoint_id=operation["id"])

    def test_transform_route_records_history_and_ui_explains_binding_behavior(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "src/ml_lab/ui/blueprint.py").read_text()
        panel = (root / "src/ml_lab/ui/static/ml_lab_artifact_workbench.js").read_text()
        template = (root / "src/ml_lab/ui/templates/ml_lab_ui/transform.html").read_text()
        self.assertIn("record_transform_result(", source)
        self.assertIn("checkpoint.operation_kind === 'tabular_transform'", panel)
        self.assertIn("selected file and operation input were left unchanged", template)


if __name__ == "__main__":
    unittest.main()
