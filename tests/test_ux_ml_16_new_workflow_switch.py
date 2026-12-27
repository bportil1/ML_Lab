"""UX-ML-16 acceptance for starting a clean workflow without deleting state."""
from pathlib import Path
import tempfile
import unittest

from ml_lab.experiments import ExperimentStore, create_workbench_instance, get_workbench_instance
from ml_lab.experiments.workbench import list_workbench_instances
from ml_lab.ui.data_intake_draft import get_intake_draft, save_intake_draft


class NewWorkflowSwitchAcceptance(unittest.TestCase):
    def test_new_workflow_has_separate_instance_and_keeps_prior_draft(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ExperimentStore(Path(temp))
            prior = create_workbench_instance(store)
            save_intake_draft(Path(temp), prior["instance_id"], "tabular", [
                {"path": "source.csv", "relative_path": "source.csv", "sha256": "abc"}
            ])

            fresh = create_workbench_instance(store)
            self.assertNotEqual(prior["instance_id"], fresh["instance_id"])
            self.assertEqual(get_workbench_instance(store, prior["instance_id"])["status"], "empty")
            self.assertIsNotNone(get_intake_draft(Path(temp), prior["instance_id"]))
            self.assertIsNone(get_intake_draft(Path(temp), fresh["instance_id"]))
            self.assertEqual({row["instance_id"] for row in list_workbench_instances(store)},
                             {prior["instance_id"], fresh["instance_id"]})

    def test_change_dataset_requires_confirmation_and_posts_new_workflow(self):
        root = Path(__file__).resolve().parents[1]
        base = (root / "src/ml_lab/ui/templates/ml_lab_ui/base.html").read_text()
        route = (root / "src/ml_lab/ui/workbench_routes.py").read_text()
        script = (root / "src/ml_lab/ui/static/ml_lab_workflow_switch.js").read_text()
        sessions = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_saved_workflows.html").read_text()
        self.assertIn("data-workflow-switch-open", base)
        self.assertIn("data-workflow-switch-dialog", base)
        self.assertIn("workbench_new_workflow", base)
        self.assertIn("@blueprint.post(\"/workbench/new-workflow\")", route)
        self.assertIn("create_workbench_instance(store)", route)
        self.assertIn("workbench_resume_workflow", route)
        self.assertIn("Resume workflow", sessions)
        self.assertIn("dialog.showModal()", script)


if __name__ == "__main__":
    unittest.main()
