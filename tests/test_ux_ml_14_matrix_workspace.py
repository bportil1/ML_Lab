"""UX-ML-14 matrix-centered intake handoff contracts."""
from pathlib import Path
import unittest


class MatrixWorkspaceAcceptance(unittest.TestCase):
    def test_workbench_opens_verified_source_in_existing_matrix_editor(self):
        root = Path(__file__).resolve().parents[1]
        routes = (root / "src/ml_lab/ui/workbench_routes.py").read_text()
        blueprint = (root / "src/ml_lab/ui/blueprint.py").read_text()
        route = routes.split('def workbench_open_matrix():', 1)[1].split(
            '@blueprint.get("/api/workbench/context")', 1)[0]
        self.assertIn('"/workbench/matrix"', routes)
        self.assertIn("verify_intake_draft", route)
        self.assertIn("verify_intake_profile", route)
        self.assertIn("matrix_editor", route)
        self.assertIn("ml_lab_path_signer", route)
        self.assertNotIn("select_workbench_dataset", route)
        self.assertIn("blueprint.ml_lab_path_signer = sign_path", blueprint)

    def test_data_and_feature_profiling_are_removed_from_primary_navigation(self):
        root = Path(__file__).resolve().parents[1]
        navigation = (root / "src/ml_lab/ui/workbench_navigation.py").read_text()
        base = (root / "src/ml_lab/ui/templates/ml_lab_ui/base.html").read_text()
        section_spec = navigation.split("SECTION_SPEC = (", 1)[1].split(")", 1)[0]
        self.assertNotIn('"data", "Data"', section_spec)
        self.assertNotIn('"profiling", "Feature Profiling"', section_spec)
        self.assertNotIn("'label': 'Data'", base)
        self.assertNotIn("'label': 'Feature Profiling'", base)

    def test_matrix_surface_preserves_embedded_values_and_shows_related_context(self):
        root = Path(__file__).resolve().parents[1]
        matrix = (root / "src/ml_lab/ui/templates/ml_lab_ui/matrix.html").read_text()
        profile = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_intake_profile.html").read_text()
        self.assertIn("Open working matrix", profile)
        self.assertIn("Embedded test records remain intact in this matrix", matrix)
        self.assertIn("No joined rows have been created", matrix)

    def test_native_structure_does_not_claim_a_flat_matrix(self):
        root = Path(__file__).resolve().parents[1]
        native = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_native_matrix_pending.html").read_text()
        self.assertIn("A matrix has not been created", native)
        self.assertIn("No flat rows", native)


if __name__ == "__main__":
    unittest.main()
