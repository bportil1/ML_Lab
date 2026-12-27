"""UX-ML-15 acceptance for persistent checkpoints and branch navigation."""
from pathlib import Path
import tempfile
import unittest

from ml_lab.artifacts.workbench import state, update


class ArtifactWorkbenchBranchAcceptance(unittest.TestCase):
    def test_branch_catalog_and_selected_checkpoint_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "source.csv").write_text("x\n1\n")
            instance = "workbench-instance"
            update(root, instance, "select", path="source.csv")
            update(root, instance, "checkpoint", label="Imported")
            first = state(root, instance)["checkpoints"][0]

            update(root, instance, "select", checkpoint_id=first["id"])
            update(root, instance, "checkpoint", label="Cleaned")
            second = next(item for item in state(root, instance)["checkpoints"]
                          if item["label"] == "Cleaned")

            update(root, instance, "select", checkpoint_id=first["id"])
            update(root, instance, "checkpoint", label="Alternate")
            alternate = next(item for item in state(root, instance)["checkpoints"]
                             if item["label"] == "Alternate")

            catalog = state(root, instance)
            self.assertEqual({branch["tip_id"] for branch in catalog["branches"]},
                             {second["id"], alternate["id"]})
            self.assertTrue(any(branch["label"] == "Imported → Cleaned"
                                for branch in catalog["branches"]))

            update(root, instance, "select_branch", checkpoint_id=alternate["id"])
            selected = state(root, instance)
            self.assertEqual(selected["selection"]["selected_checkpoint"], alternate["id"])
            self.assertEqual(selected["selected_branch"], alternate["id"])
            self.assertEqual([item["label"] for item in selected["history"]],
                             ["Imported", "Alternate"])

    def test_workbench_is_in_page_grid_and_shows_explicit_selections(self):
        root = Path(__file__).resolve().parents[1]
        base = (root / "src/ml_lab/ui/templates/ml_lab_ui/base.html").read_text()
        panel = (root / "src/ml_lab/ui/templates/ml_lab_ui/_artifact_workbench.html").read_text()
        script = (root / "src/ml_lab/ui/static/ml_lab_artifact_workbench.js").read_text()
        include = '{% include "ml_lab_ui/_artifact_workbench.html" %}'
        self.assertLess(base.index(include), base.index("</div>\n  {% block scripts"))
        self.assertIn("data-awb-checkpoint-select", panel)
        self.assertIn("data-awb-branch-select", panel)
        self.assertIn("data-awb-history", panel)
        self.assertIn("select_branch", script)
        self.assertIn("Selecting a file or checkpoint does not change the operation input.", panel)


if __name__ == "__main__":
    unittest.main()
