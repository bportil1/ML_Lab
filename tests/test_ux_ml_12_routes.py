"""Optional Flask smoke checks for the user-declared data-path entry."""
import importlib.util
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("flask"), "Flask is unavailable")
class DataPathRouteAcceptance(unittest.TestCase):
    def test_root_entry_and_mode_gated_structural_navigation(self):
        from flask import Flask
        from ml_lab.ui import create_ui_blueprint

        with tempfile.TemporaryDirectory() as project:
            app = Flask(__name__)
            app.config.update(TESTING=True, SECRET_KEY="local-test")
            app.register_blueprint(
                create_ui_blueprint(name="ml", experiment_project_root=project),
                url_prefix="/ml",
            )
            client = app.test_client()
            entry = client.get("/ml/")
            self.assertEqual(entry.status_code, 302)
            self.assertTrue(entry.headers["Location"].endswith("/ml/workbench/data-path"))

            chooser = client.get("/ml/workbench/data-path")
            self.assertEqual(chooser.status_code, 200)
            self.assertIn(b"embedded_test_records", chooser.data)

            selected = client.post("/ml/workbench/data-path", data={"mode": "tabular"})
            self.assertTrue(selected.headers["Location"].endswith("/ml/workbench/intake"))
            intake = client.get(selected.headers["Location"])
            self.assertEqual(intake.status_code, 200)
            self.assertIn(b"Choose a source", intake.data)
            profiling = client.get("/ml/workbench/feature-profiling")
            self.assertEqual(profiling.status_code, 200)
            self.assertNotIn(b"Structural Uncertainty", profiling.data)

            client.post("/ml/workbench/data-path", data={"mode": "header_hierarchy"})
            profiling = client.get("/ml/workbench/feature-profiling")
            self.assertIn(b"Structural Uncertainty", profiling.data)


if __name__ == "__main__":
    unittest.main()
