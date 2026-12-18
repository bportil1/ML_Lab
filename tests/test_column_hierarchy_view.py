import unittest

from ml_lab.ui.feature_hierarchy import column_hierarchy


class ColumnHierarchyTest(unittest.TestCase):
    def test_shared_prefixes_and_exact_bindings(self):
        tree = column_hierarchy([
            '__source_file', '@id', 'Metrics/Coverage', 'Metrics/IssueCount',
            'Owner/Email', 'Owner/Name', 'Repository/Language',
            'Repository/Visibility', 'Repository/Visibility/@xsi:nil', 'Tags/Tag',
            'Comments',
        ])
        self.assertEqual(tree['column_count'], 11)
        self.assertEqual(tree['children']['Metrics']['column_count'], 2)
        repo = tree['children']['Repository']
        self.assertEqual(repo['children']['Visibility']['columns'], ['Repository/Visibility'])
        self.assertEqual(repo['children']['Visibility']['children']['@xsi:nil']['columns'],
                         ['Repository/Visibility/@xsi:nil'])
        self.assertEqual(tree['children']['Tags']['children']['Tag']['columns'], ['Tags/Tag'])

    def test_preserves_original_names_and_literal_paths(self):
        tree = column_hierarchy(['/A/B', 'A/B', 'A/{https://example.org/ns}Field',
                                 'A//B', 'https://example.org', r'A/escaped\/name'])
        a = tree['children']['A']
        self.assertEqual(a['children']['B']['columns'], ['/A/B', 'A/B'])
        self.assertIn('{https://example.org/ns}Field', a['children'])
        self.assertIn('escaped/name', a['children'])
        self.assertEqual(tree['children']['A//B']['columns'], ['A//B'])
        self.assertEqual(tree['children']['https://example.org']['columns'], ['https://example.org'])

    def test_flat_names_remain_independent(self):
        tree = column_hierarchy(['Name', 'Comments', '__source_record_id'])
        self.assertEqual(list(tree['children']), ['Name', 'Comments', '__source_record_id'])
        self.assertEqual(tree['column_count'], 3)


if __name__ == '__main__':
    unittest.main()
