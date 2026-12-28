"""Synthetic tests for explicit comment links and nested test relationships."""
import csv
import io
import json
import unittest

from ml_lab.test_comment_links import link_comments, parse_comments


class TestCommentLinks(unittest.TestCase):
    def test_explicit_groups_and_selected_child_field(self):
        comments = parse_comments(json.dumps({"records": [
            {"text": "C T0510 description$"},
            {"text": "C T0300 test group 1\nT0700 test group 2$"},
            {"text": "T9999 test group 3"}]}), ".json")
        data = io.StringIO()
        writer = csv.writer(data)
        writer.writerow(["test_instances"])
        writer.writerow([json.dumps([{"@ID": "0300", "children": [{"@ID": "0700"}]}])])
        writer.writerow([json.dumps([{"@ID": "0510"}])])
        result = link_comments(comments, data.getvalue(), "test_instances", "children")
        self.assertEqual(len(result["candidate_links"]), 3)
        self.assertEqual(len(result["explicit_groups"]), 3)
        self.assertFalse(result["explicit_groups"][-1]["matched"])
        self.assertEqual(result["group_edges"], [{"source": "1", "target": "2", "occurrence_count": 1}])
        self.assertEqual(result["test_edges"], [{"source": "T0300", "target": "T0700", "occurrence_count": 1}])
        self.assertEqual(link_comments(comments, data.getvalue(), "test_instances")["test_edges"], [])

    def test_bad_rows_and_unmatched_mentions(self):
        data = 'test_instances\nnot-json\n'
        result = link_comments([{"text": "T0510"}], data, "test_instances")
        self.assertEqual(len(result["test_parse_issues"]), 1)
        self.assertEqual(result["mentions"][0]["occurrence_count"], 0)
        with self.assertRaises(ValueError):
            parse_comments('[{"wrong":"T0510"}]', ".json")


if __name__ == "__main__":
    unittest.main()
