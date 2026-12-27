"""UX-ML-12 explicit data-path declaration and structural tool visibility."""
from pathlib import Path
import tempfile
import unittest

from ml_lab.ui.data_path_modes import (
    DATA_PATH_MODES, get_data_path_mode, set_data_path_mode,
    supports_structured_tools,
)


class DataPathModeAcceptance(unittest.TestCase):
    def test_declared_mode_persists_per_workbench_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(get_data_path_mode(directory, "instance-a"))
            self.assertEqual(set_data_path_mode(directory, "instance-a", "embedded_test_records"),
                             "embedded_test_records")
            self.assertEqual(set_data_path_mode(directory, "instance-b", "tabular"), "tabular")
            self.assertEqual(get_data_path_mode(directory, "instance-a"), "embedded_test_records")
            self.assertEqual(get_data_path_mode(directory, "instance-b"), "tabular")

    def test_unknown_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "listed data paths"):
                set_data_path_mode(directory, "instance-a", "guessed_from_file")

    def test_only_declared_structural_paths_show_structural_tools(self):
        expected = {
            "tabular": False,
            "native_hierarchical": True,
            "header_hierarchy": True,
            "related_files": False,
            "embedded_test_records": True,
            None: False,
        }
        self.assertEqual({mode: supports_structured_tools(mode) for mode in expected}, expected)
        self.assertEqual(len({item["id"] for item in DATA_PATH_MODES}), 5)

    def test_entry_page_and_navigation_use_explicit_selection(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_data_path.html").read_text()
        routes = (root / "src/ml_lab/ui/workbench_routes.py").read_text()
        navigation = (root / "src/ml_lab/ui/workbench_navigation.py").read_text()
        host_routes = (root / "src/ml_lab/ui/blueprint.py").read_text()
        self.assertIn('name="mode"', template)
        self.assertIn("will not silently change", template)
        self.assertIn("set_data_path_mode", routes)
        self.assertIn("structured_tools_allowed", navigation)
        self.assertIn("workbench_data_path", host_routes)


if __name__ == "__main__":
    unittest.main()
