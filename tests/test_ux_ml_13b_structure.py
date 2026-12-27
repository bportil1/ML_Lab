"""UX-ML-13B explicit, source-bound structure choices."""
import csv
from pathlib import Path
import tempfile
import unittest

from ml_lab.ui.data_intake_draft import inspect_declared_sources, save_intake_draft
from ml_lab.ui.data_intake_structure import (
    choose_relation_primary,
    get_intake_structure, inspect_structure_options, save_intake_structure,
    select_intake_structure, select_relation_keys, verify_intake_structure,
)


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


class GuidedStructureAcceptance(unittest.TestCase):
    def test_header_path_is_an_explicit_choice_and_retains_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "nested.csv"
            write_csv(source, [["tests/prr", "tests/score"], ["A", "7"], ["B", "9"]])
            draft = {"mode": "header_hierarchy", "sources":
                     inspect_declared_sources(root, "header_hierarchy", str(source))}
            result = select_intake_structure(root, "header_hierarchy", draft, {
                "header_mode_0": "present", "header_layout": "slash_paths",
            })
            item = result["sources"][0]
            self.assertEqual(item["columns"], ["tests/prr", "tests/score"])
            self.assertEqual(item["column_paths"], [["tests"], ["tests", "prr"], ["tests", "score"]])
            self.assertEqual(item["layout"], "slash_paths")

    def test_flat_mode_requires_header_choice_and_preserves_selected_record_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "records.csv"
            write_csv(source, [["case_id", "test_instances"],
                               ["A", '[{"score": 7}]'], ["B", '[{"score": 9}]']])
            draft = {"mode": "embedded_test_records", "sources":
                     inspect_declared_sources(root, "embedded_test_records", str(source))}
            with self.assertRaisesRegex(ValueError, "header row"):
                select_intake_structure(root, "embedded_test_records", draft, {})
            result = select_intake_structure(root, "embedded_test_records", draft,
                                             {"header_mode_0": "present"})
            item = result["sources"][0]
            self.assertEqual(item["columns"], ["case_id", "test_instances"])
            self.assertEqual(item["layout"], "flat")
            self.assertNotIn('{"score"', str(item))

    def test_header_hierarchy_rejects_path_decoding_without_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "nested.csv"
            write_csv(source, [["tests/prr", "tests/score"], ["A", "7"]])
            draft = {"mode": "header_hierarchy", "sources":
                     inspect_declared_sources(root, "header_hierarchy", str(source))}
            with self.assertRaisesRegex(ValueError, "requires a header row"):
                select_intake_structure(root, "header_hierarchy", draft, {
                    "header_mode_0": "absent", "header_layout": "slash_paths",
                })

    def test_xml_record_root_must_be_one_of_inspected_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tests.xml"
            source.write_text("<suite><test><score>7</score></test><test><score>9</score></test></suite>",
                              encoding="utf-8")
            draft = {"mode": "native_hierarchical", "sources":
                     inspect_declared_sources(root, "native_hierarchical", str(source))}
            options = inspect_structure_options(root, draft)
            candidates = options[0]["record_candidates"]
            self.assertTrue(candidates)
            selected = candidates[0]["canonical_path"]
            result = select_intake_structure(root, "native_hierarchical", draft,
                                             {"record_root_0": selected})
            self.assertEqual(result["sources"][0]["record_root"], selected)
            with self.assertRaisesRegex(ValueError, "listed for"):
                select_intake_structure(root, "native_hierarchical", draft,
                                        {"record_root_0": "/not/a/candidate"})

    def test_json_scope_is_explicitly_kept_as_a_whole_document(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text('{"tests": [{"id": "A"}]}', encoding="utf-8")
            draft = {"mode": "native_hierarchical", "sources":
                     inspect_declared_sources(root, "native_hierarchical", str(source))}
            result = select_intake_structure(root, "native_hierarchical", draft,
                                             {"json_scope_0": "whole_document"})
            self.assertEqual(result["sources"][0]["json_scope"], "whole_document")

    def test_related_files_require_explicit_primary_and_key_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            people = root / "people.csv"
            tests = root / "tests.csv"
            results = root / "results.csv"
            write_csv(people, [["person_id", "name"], ["P1", "A"]])
            write_csv(tests, [["test_id", "person_ref"], ["T1", "P1"]])
            write_csv(results, [["case", "test_ref", "score"], ["C1", "T1", "7"]])
            paths = f"{people}\n{tests}\n{results}"
            draft = {"mode": "related_files", "sources":
                     inspect_declared_sources(root, "related_files", paths)}
            structure = select_intake_structure(root, "related_files", draft, {
                "header_mode_0": "present", "header_mode_1": "present",
                "header_mode_2": "present",
            })
            with self.assertRaisesRegex(ValueError, "primary table"):
                select_relation_keys(structure, {})
            structure = choose_relation_primary(structure, "people.csv")
            joined = select_relation_keys(structure, {
                "primary_key_1": "person_id", "source_key_1": "person_ref",
                "primary_key_2": "person_id", "source_key_2": "test_ref",
            })
            self.assertEqual(joined["primary_source"], "people.csv")
            self.assertEqual(len(joined["relation_mappings"]), 2)
            self.assertEqual(joined["relation_mappings"][0]["source_path"], "tests.csv")
            self.assertEqual(choose_relation_primary(joined, "people.csv")["relation_mappings"],
                             joined["relation_mappings"])
            self.assertEqual(choose_relation_primary(joined, "tests.csv")["relation_mappings"], [])
            with self.assertRaisesRegex(ValueError, "Choose a key column"):
                select_relation_keys(structure, {
                    "primary_key_1": "missing", "source_key_1": "person_ref",
                    "primary_key_2": "person_id", "source_key_2": "test_ref",
                })

    def test_join_mapping_is_not_materialized(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "src/ml_lab/ui/templates/ml_lab_ui/workbench_intake_structure.html").read_text()
        routes = (root / "src/ml_lab/ui/workbench_routes.py").read_text()
        self.assertIn("Save join-key mappings", template)
        self.assertIn("No join, row expansion", template)
        self.assertIn("choose_relation_primary", routes)
        self.assertIn("select_relation_keys", routes)

    def test_structure_is_persisted_per_instance_and_invalidated_with_new_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            write_csv(source, [["x", "y"], ["1", "2"]])
            draft = {"mode": "tabular", "sources":
                     inspect_declared_sources(root, "tabular", str(source))}
            structure = select_intake_structure(root, "tabular", draft,
                                                {"header_mode_0": "present"})
            save_intake_structure(root, "instance-a", structure)
            saved = get_intake_structure(root, "instance-a")
            self.assertIsNotNone(verify_intake_structure(draft, saved, "tabular"))
            self.assertIsNone(get_intake_structure(root, "instance-b"))
            changed = {"mode": "tabular", "sources": [{**draft["sources"][0], "sha256": "changed"}]}
            self.assertIsNone(verify_intake_structure(changed, saved, "tabular"))


if __name__ == "__main__":
    unittest.main()
