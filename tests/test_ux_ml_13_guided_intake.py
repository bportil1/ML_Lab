"""UX-ML-13 guided intake source selection and review contracts."""
from pathlib import Path
import csv
import tempfile
import unittest

from ml_lab.ui.data_intake_draft import (
    existing_dataset_sources, get_intake_draft, inspect_declared_sources,
    save_intake_draft, verify_intake_draft,
)


class GuidedIntakeAcceptance(unittest.TestCase):
    def test_embedded_record_mode_inspects_outer_table_without_expanding_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "embedded.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["case_id", "test_instances"])
                writer.writerow(["A", '[{"score": 7}]'])
                writer.writerow(["B", '[{"score": 9}]'])
            [summary] = inspect_declared_sources(root, "embedded_test_records", str(source))

            self.assertEqual(summary["parse_status"], "parsed")
            self.assertEqual(summary["column_count"], 2)
            self.assertIsInstance(summary["has_header"], bool)
            self.assertNotIn("test_instances", summary)
            self.assertNotIn("[{", str(summary))

    def test_declared_mode_rejects_a_different_file_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text('{"records": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV/TSV files only"):
                inspect_declared_sources(root, "tabular", str(source))
            wrong_family = root / "ordinary.csv"
            wrong_family.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON/XML files only"):
                inspect_declared_sources(root, "native_hierarchical", str(wrong_family))

    def test_related_file_mode_requires_multiple_distinct_project_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "people.csv"
            second = root / "tests.tsv"
            first.write_text("person_id,name\n1,A\n", encoding="utf-8")
            second.write_text("person_id\ttest_id\n1\tT1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two"):
                inspect_declared_sources(root, "related_files", str(first))
            results = inspect_declared_sources(root, "related_files", f"{first}\n{second}")
            self.assertEqual([item["relative_path"] for item in results], ["people.csv", "tests.tsv"])

    def test_native_json_and_xml_reviews_report_format_details(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            json_source = root / "source.json"
            xml_source = root / "source.xml"
            json_source.write_text('{"tests": [{"id": "A"}]}', encoding="utf-8")
            xml_source.write_text("<results><test id='A'/></results>", encoding="utf-8")
            [json_review] = inspect_declared_sources(root, "native_hierarchical", str(json_source))
            [xml_review] = inspect_declared_sources(root, "native_hierarchical", str(xml_source))
            self.assertEqual(json_review["top_level_kind"], "object")
            self.assertEqual(json_review["top_level_item_count"], 1)
            self.assertEqual(xml_review["xml"]["root_tag"], "results")
            self.assertGreater(xml_review["xml"]["element_count"], 0)

    def test_saved_review_is_instance_scoped_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            source.write_text("x,y\n1,2\n", encoding="utf-8")
            summaries = inspect_declared_sources(root, "tabular", str(source))
            save_intake_draft(root, "instance-a", "tabular", summaries)
            self.assertIsNotNone(get_intake_draft(root, "instance-a"))
            self.assertIsNone(get_intake_draft(root, "instance-b"))
            verify_intake_draft(root, get_intake_draft(root, "instance-a"))
            source.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source changed after inspection"):
                verify_intake_draft(root, get_intake_draft(root, "instance-a"))

    def test_existing_derived_datasets_are_offered_only_for_tabular_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            derived = root / "analysis" / "data" / "derived"
            derived.mkdir(parents=True)
            (derived / "prepared.csv").write_text("x,y\n1,2\n", encoding="utf-8")
            candidates = existing_dataset_sources(root, {"status": "empty"}, "tabular")
            self.assertEqual([item["path"] for item in candidates],
                             ["analysis/data/derived/prepared.csv"])
            self.assertEqual(existing_dataset_sources(root, {"status": "empty"},
                                                      "native_hierarchical"), [])

    def test_workbench_source_selection_does_not_activate_a_dataset(self):
        root = Path(__file__).resolve().parents[1]
        all_routes = (root / "src/ml_lab/ui/workbench_routes.py").read_text()
        routes = all_routes.split('def workbench_intake():', 1)[1].split(
            '@blueprint.get("/api/workbench/context")', 1)[0]
        template = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_intake.html").read_text()
        self.assertIn('"/workbench/intake"', all_routes)
        self.assertIn("save_intake_draft", routes)
        self.assertNotIn("select_workbench_dataset", routes)
        self.assertIn("does not", template)
        self.assertIn("Embedded record handling remains unchanged", template)


if __name__ == "__main__":
    unittest.main()
