"""Optional Flask route acceptance for STN-12."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_lab.data.matrix_owner import resolve_matrix_source

FIXTURE = Path(__file__).parent / "fixtures" / "stn00" / "embedded_test_records.csv"


@unittest.skipUnless(importlib.util.find_spec("flask"), "Flask UI extra not installed")
class CheckpointRoutes(unittest.TestCase):
    def test_save_restore_and_open(self):
        from flask import Flask
        from ml_lab.ui import create_ui_blueprint
        with tempfile.TemporaryDirectory() as directory, patch(
                "ml_lab.data.matrix_owner._contract", return_value=(lambda x: x, None)):
            root = Path(directory)
            path = root / "tests.csv"
            path.write_bytes(FIXTURE.read_bytes())
            snapshot = resolve_matrix_source(path, header_mode="present")
            source, column = snapshot["source"], snapshot["columns"][1]["id"]
            app = Flask(__name__)
            app.config["TESTING"] = True
            bp = create_ui_blueprint(name="stn12", experiment_project_root=root)
            app.register_blueprint(bp, url_prefix="/ml")
            client = app.test_client()
            token = bp.ml_lab_path_signer(str(path))
            url = "/ml/data/source/" + token + "/matrix/test-checkpoints?header_mode=present"
            saved = client.post(url, json={"mode": "save", "source": source, "column_id": column,
                "rules": [{"kind": "nested", "field": "children"}], "parent_id": None, "label": "Root"})
            self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
            checkpoint = saved.get_json()["checkpoint"]
            listed = client.post(url, json={"mode": "list", "source": source, "column_id": column})
            self.assertEqual(listed.get_json()["checkpoints"][0]["id"], checkpoint["id"])
            restored = client.post(url, json={"mode": "restore", "source": source, "checkpoint_id": checkpoint["id"]})
            self.assertEqual(restored.status_code, 200)
            opened = client.get("/ml/workbench/structured-test-checkpoint/open",
                                query_string={"checkpoint_id": checkpoint["id"]})
            self.assertEqual(opened.status_code, 302)
            self.assertIn("test_checkpoint=" + checkpoint["id"], opened.location)
            path.write_text("a,b\nx,y\n")
            self.assertEqual(client.post(url, json={"mode": "restore", "source": source,
                "checkpoint_id": checkpoint["id"]}).status_code, 409)


if __name__ == "__main__":
    unittest.main()
