# ML_Lab usability acceptance

Apply UX-ML-01 through UX-ML-10 in order. Run the local checks from the
ML_Lab repository root.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_ux_ml_10*.py' -v
```

The checks cover checkpoint branching, file-change detection, instance
isolation, header hierarchy, job observation lifecycle and selected template
contracts. The Flask smoke check runs when Flask is installed.

## Walkthrough on the installed application

| Area | Check |
| --- | --- |
| Data | Select a local file with the browser. Confirm its full path and destination are visible. Reopen a saved XML collection draft. |
| Navigation | Open Feature Profiling, then Structural Uncertainty. Confirm the active dataset stays selected and navigation remains in the intended pane. |
| Profiling | Remove and restore a feature. Confirm removed sections stay absent and dataset change is available. |
| Graph | Open a table with headers such as `tests/prr`. Check separate segment labels and run network-wide analysis. Verify available evidence appears on the graph. |
| Artifacts | Select a file without changing the bound transform input. Create a checkpoint, branch from it, and inspect the recorded paths. |
| Feedback | Start a long operation. Confirm only its panel is disabled, progress is visible nearby, and errors appear near the action. |
| Jobs | Inspect a running and a completed job. Check elapsed time and the limits of CPU and GPU reporting. |

Record failures with the action, visible result and relevant local error.
Browser interaction, hosted integration and perceived load times require
verification on the installed application.
