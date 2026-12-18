# Column hierarchy view

Open a dataset in the workbench and go to Feature Profiling. Inspect the dataset
to display the column hierarchy. Expand branches and select an exact column
to open its existing distribution and statistics. The flat metadata table and
relationship matrix remain available.

The Matrix view also offers **Inspect column path hierarchy**. This view is
read-only and does not change the working matrix.

For example, `Repository/Visibility/@xsi:nil` appears under Repository,
Visibility, then the attribute. The `Repository/Visibility` column remains
selectable even when it has child paths. `Tags/Tag` appears under Tags.

Slash-separated names describe groups of columns. This view cannot recover
individual XML occurrences, repeated values, or original parent records from
headers alone. Use the verified XML collection and its population links for
those relationships. Malformed paths remain literal column names.
