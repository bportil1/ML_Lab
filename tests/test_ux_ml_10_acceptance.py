"""Local acceptance checks for UX-ML-01–09. Run with unittest."""
from pathlib import Path
import tempfile
import importlib.util
import unittest

from ml_lab.artifacts.workbench import state, update, transform_input
from ml_lab.ui.header_hierarchy import header_topology
from ml_lab.ui.job_observation import JobObservations


class WorkbenchAcceptance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "a.csv").write_text("x,y\n1,2\n")
        (self.root / "b.csv").write_text("x,y\n3,4\n")

    def test_selection_does_not_rebind_and_checkpoints_branch(self):
        update(self.root, "one", "select", path="a.csv")
        update(self.root, "one", "bind")
        parent = update(self.root, "one", "checkpoint")["checkpoints"][0]
        update(self.root, "one", "select", path="b.csv")
        self.assertEqual(transform_input(self.root, "one"), self.root / "a.csv")
        update(self.root, "one", "select", checkpoint_id=parent["id"])
        children = update(self.root, "one", "checkpoint")["checkpoints"]
        self.assertTrue(any(c["parent_id"] == parent["id"] for c in children))
        (self.root / "a.csv").write_text("x,y\n9,9\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            transform_input(self.root, "one")
        self.assertEqual((self.root / parent["path"]).read_text(), "x,y\n1,2\n")

    def test_instance_and_project_boundaries(self):
        update(self.root, "one", "select", path="a.csv")
        self.assertFalse(state(self.root, "two")["selection"])
        with self.assertRaises(ValueError):
            update(self.root, "one", "select", path="../outside.csv")
        update(self.root, "one", "clear")
        with self.assertRaises(ValueError):
            update(self.root, "one", "bind")


class GraphAndJobsAcceptance(unittest.TestCase):
    def test_nested_headers_have_distinct_levels_and_exact_bindings(self):
        headers = ["tests/prr", "tests/result", "tests"]
        nodes, edges, bindings, policy, _ = header_topology(
            headers, table_name="main_matrix", policy="auto")
        self.assertEqual(policy, "paths:/")
        self.assertEqual([n["label"] for n in nodes], ["main_matrix", "tests", "prr", "result"])
        by_id = {n["id"]: n for n in nodes}
        self.assertEqual([b["variable_id"] for b in bindings], headers)
        self.assertEqual([by_id[b["node_id"]]["label"] for b in bindings], ["prr", "result", "tests"])
        self.assertEqual(len(edges), 3)

    def test_flat_override_preserves_literal_names(self):
        nodes, _, _, _, _ = header_topology(["tests/prr"], table_name="table", policy="flat")
        self.assertEqual([n["label"] for n in nodes], ["table", "tests/prr"])

    def test_job_lifecycle_and_scope(self):
        jobs, other = JobObservations(), JobObservations()
        with self.assertRaisesRegex(RuntimeError, "failure"):
            with jobs.worker("job", "profile"):
                self.assertEqual(jobs.snapshots()[0]["worker_state"], "running")
                self.assertFalse(other.snapshots())
                raise RuntimeError("failure")
        row = jobs.snapshots()[0]
        self.assertEqual(row["worker_state"], "finished")
        self.assertGreaterEqual(row["elapsed_seconds"], 0)


class InterfaceContractAcceptance(unittest.TestCase):
    def test_profile_and_artifact_controls_remain_separate(self):
        ui = Path(__file__).resolve().parents[1] / "src/ml_lab/ui"
        templates = ui / "templates/ml_lab_ui"
        profile = (templates / "workbench_feature_profiling.html").read_text()
        for removed in ("<h2>Selected feature</h2>", "<h2>Dependency matrix</h2>",
                        "<h2>Selected relationship</h2>", "<th>Zero rate</th>"):
            self.assertNotIn(removed, profile)
        self.assertIn("Remove feature", profile)
        self.assertIn("Restore", profile)
        base = (templates / "base.html").read_text()
        self.assertIn('{% include "ml_lab_ui/_artifact_workbench.html" %}', base)
        self.assertIn("ml_lab_operation_feedback.js", base)


@unittest.skipUnless(importlib.util.find_spec("flask"), "Flask is not installed")
class MountedSmokeAcceptance(unittest.TestCase):
    def test_empty_workbench_pages_render(self):
        from flask import Flask
        from ml_lab.ui import create_ui_blueprint
        with tempfile.TemporaryDirectory() as root:
            app = Flask(__name__)
            app.config.update(TESTING=True, SECRET_KEY="local-test-only")
            app.register_blueprint(create_ui_blueprint(name="ml", experiment_project_root=root),
                                   url_prefix="/ml")
            client = app.test_client()
            for route in ("/ml/data", "/ml/workbench/feature-profiling",
                          "/ml/workbench/structured", "/ml/workbench/artifacts",
                          "/ml/api/workbench/context", "/ml/api/workbench/file-context"):
                with self.subTest(route=route):
                    self.assertEqual(client.get(route).status_code, 200)


if __name__ == "__main__":
    unittest.main()
