"""UX-ML-13D per-field profile contracts for guided intake."""
import csv
from pathlib import Path
import tempfile
import unittest

from ml_lab.ui.data_intake_draft import inspect_declared_sources
from ml_lab.ui.data_intake_profile import (
    build_intake_profile, get_intake_profile, save_intake_profile,
    verify_intake_profile,
)
from ml_lab.ui.data_intake_structure import (
    choose_relation_primary, select_intake_structure, select_relation_keys,
)


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


def selected_structure(root, mode, paths, form):
    draft = {"mode": mode, "sources": inspect_declared_sources(root, mode, paths)}
    return draft, select_intake_structure(root, mode, draft, form)


class GuidedFieldProfileAcceptance(unittest.TestCase):
    def test_profile_honors_explicit_header_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "headerless.csv"
            write_csv(source, [["alpha", "10"], ["beta", "20"]])
            draft, structure = selected_structure(
                root, "tabular", str(source), {"header_mode_0": "absent"},
            )
            profile = build_intake_profile(root, "tabular", draft, structure)
            item = profile["sources"][0]
            self.assertEqual([field["name"] for field in item["fields"]], ["column_1", "column_2"])
            self.assertEqual(item["source_row_count"], 2)
            self.assertFalse(item["sampled"])
            self.assertFalse(profile["pairwise_relationships_computed"])
            self.assertNotIn("relationships", item)

    def test_embedded_test_cells_are_profiled_as_outer_table_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "embedded.csv"
            write_csv(source, [["case_id", "test_instances"],
                               ["A", '[{"score": 7}]'], ["B", '[{"score": 9}]']])
            draft, structure = selected_structure(
                root, "embedded_test_records", str(source), {"header_mode_0": "present"},
            )
            profile = build_intake_profile(root, "embedded_test_records", draft, structure)
            fields = profile["sources"][0]["fields"]
            self.assertEqual([field["name"] for field in fields], ["case_id", "test_instances"])
            self.assertNotIn('{"score"', str(profile))
            self.assertFalse(profile["pairwise_relationships_computed"])

    def test_related_files_profile_requires_saved_direct_key_mappings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary = root / "people.csv"
            secondary = root / "tests.csv"
            write_csv(primary, [["person_id", "name"], ["P1", "A"]])
            write_csv(secondary, [["subject_ref", "test_id"], ["P1", "T1"]])
            draft, structure = selected_structure(
                root, "related_files", f"{primary}\n{secondary}",
                {"header_mode_0": "present", "header_mode_1": "present"},
            )
            with self.assertRaisesRegex(ValueError, "reference table"):
                build_intake_profile(root, "related_files", draft, structure)
            structure = choose_relation_primary(structure, "people.csv")
            structure = select_relation_keys(structure, {
                "primary_key_1": "person_id", "source_key_1": "subject_ref",
            })
            profile = build_intake_profile(root, "related_files", draft, structure)
            self.assertEqual(len(profile["sources"]), 2)
            self.assertTrue(all(item["status"] == "profiled" for item in profile["sources"]))
            self.assertFalse(profile["pairwise_relationships_computed"])

    def test_native_hierarchical_source_keeps_no_inferred_table_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text('{"tests": [{"id": "T1"}]}', encoding="utf-8")
            draft, structure = selected_structure(
                root, "native_hierarchical", str(source), {"json_scope_0": "whole_document"},
            )
            profile = build_intake_profile(root, "native_hierarchical", draft, structure)
            self.assertEqual(profile["status"], "native_structure_reviewed")
            self.assertNotIn("fields", profile["sources"][0])

    def test_profile_is_resumable_and_invalidated_by_structure_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "values.csv"
            write_csv(source, [["value"], ["1"], ["2"]])
            draft, structure = selected_structure(
                root, "tabular", str(source), {"header_mode_0": "present"},
            )
            profile = build_intake_profile(root, "tabular", draft, structure)
            save_intake_profile(root, "instance-a", profile, structure)
            saved = get_intake_profile(root, "instance-a")
            self.assertIsNotNone(verify_intake_profile(structure, saved, "tabular"))
            self.assertIsNone(get_intake_profile(root, "instance-b"))
            changed = {**structure, "sources": [{**structure["sources"][0], "header_mode": "absent"}]}
            self.assertIsNone(verify_intake_profile(changed, saved, "tabular"))

    def test_profile_screen_is_explicit_and_omits_pairwise_sections(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_intake_profile.html").read_text()
        self.assertIn("Run field profile", template)
        self.assertIn("No profile runs automatically", template)
        self.assertNotIn("Dependency matrix", template)
        self.assertNotIn("Selected relationship", template)


if __name__ == "__main__":
    unittest.main()
