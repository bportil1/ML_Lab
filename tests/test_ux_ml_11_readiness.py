"""UX-ML-11 readiness and context status acceptance."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReadinessAcceptance(unittest.TestCase):
    def test_permanent_checking_labels_are_removed(self):
        template = (ROOT / "src/ml_lab/ui/templates/ml_lab_ui/base.html").read_text()
        self.assertNotIn("Checking dataset readiness", template)
        self.assertNotIn("Checking selection", template)
        self.assertIn("Choose or inspect a dataset", template)

    def test_runtime_status_cases(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is unavailable for the browser-script runtime test")
        subprocess.run(
            [node, "--test", str(ROOT / "tests/test_ux_ml_11_readiness.cjs")],
            cwd=ROOT, check=True,
        )


if __name__ == "__main__":
    unittest.main()
