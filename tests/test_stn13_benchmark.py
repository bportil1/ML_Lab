"""STN-13 deterministic fixtures and isolated local measurements."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ml_lab.data.structured_test_benchmark import write_fixture


class BenchmarkTests(unittest.TestCase):
    def test_fixture_is_deterministic_and_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.csv", Path(directory) / "b.csv"
            write_fixture(a, 8, 4, 3, 2)
            write_fixture(b, 8, 4, 3, 2)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with a.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(json.loads(rows[0]["test_instances"])[0]["@ID"], "000")
            with self.assertRaises(FileExistsError):
                write_fixture(a, 1, 1, 1, 1)

    def test_isolated_report_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            command = [sys.executable, "-m", "ml_lab.data.structured_test_benchmark",
                       "--rows", "6", "--owner-only", "--stages", "source", "graph",
                       "--output", str(output)]
            first = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(first.returncode, 0, first.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report["shared_validation"], "skipped_owner_only")
            self.assertTrue(report["source_revision_consistent"])
            self.assertEqual([r["stage"] for r in report["runs"]], ["source", "graph"])
            graph = report["runs"][1]["measurement"]
            self.assertEqual(graph["result"]["rows"], 6)
            self.assertEqual(graph["result"]["occurrences"], 36)
            self.assertEqual(set(graph["phase_seconds"]), {"source", "index", "network", "graph"})
            self.assertGreaterEqual(graph["seconds"], 0)
            original = output.read_bytes()
            second = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
