# ML_Lab — Installation Guide

**PREPARED & AUTHORED BY**

**BRYAN PORTILLO**

*ML_Lab software development and documentation*

**Audience:** Independent users, researchers, and users integrating ML_Lab with Project Assistant Host (PAH).

**Scope:** Source-based local installation for this ML_Lab release (package version `0.32.0`).

---

## 1. Choose an installation mode

| Mode | Install | Use |
| --- | --- | --- |
| **Core / CLI / Python** | Base package | Dataset inspection, registered methods, and headless operations. |
| **Standalone web UI** | `ui` extra and compatible PAH_Shared | Five-section ML_Lab workbench; PAH host not required. |
| **Neural or energy-based analysis** | `neural` / `energy` extras | Optional PyTorch-backed training and models. |
| **PAH-integrated module** | ML_Lab plus a compatible PAH installation | PAH discovery, orchestration, context, and instance management. |

All operations are intended for local research inputs unless the user explicitly configures an external data source or service. Installation with pip can use a configured package index; offline use requires locally available dependencies.

## 2. Requirements

- Python **3.10 or newer** (`pyproject.toml`).
- A local ML_Lab source checkout or authorized source archive.
- Python build tooling compatible with `setuptools>=68` and `wheel`.
- Core dependencies: NumPy, pandas, scikit-learn, and joblib (installed with the base package).
- **Flask** for the local web interface; **PAH_Shared >=0.4,<0.5** for the `ui` extra and shared visualization/matrix resources.
- **PyTorch >=2.0** for `neural`, `energy`, and selected generative or representation functions.

The `pah-shared` dependency may be available only in your local research installation, not on your public package index. A failed lookup does not mean PAH itself must be installed; it means the compatible shared package must be supplied through an authorized source or wheel.

## 3. Install ML_Lab independently

From the root of the standalone ML_Lab repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ml-lab --help
ml-lab list-estimators
```

This installs the CLI and Python package without Flask or PyTorch unless another dependency requests them. A minimal Python check:

```bash
python -c "import ml_lab; print(ml_lab.__version__)"
```

To use ML_Lab's headless scientific functions from another Python application, import modules such as `ml_lab.data`, `ml_lab.classification`, `ml_lab.regression`, `ml_lab.clustering`, or `ml_lab.representation` as needed.

### Optional: local graphical interface

First ensure that the compatible `pah-shared` package can be resolved by your environment (for example, install its local distribution or a compatible local wheel). Then:

```bash
python -m pip install -e '.[ui]'
ml-lab ui --host 127.0.0.1 --port 5055
```

Open `http://127.0.0.1:5055`. Change the port if another local process is already using it. The default bind is local-only; exposing the development server on an external network is not the intended deployment mode.

The `flask` extra installs Flask without declaring the full shared-UI dependency:

```bash
python -m pip install -e '.[flask]'
```

That can be useful for application integration, but **some UI pages and shared graph/matrix assets may still require PAH_Shared**. Use `ui` for the documented full graphical installation.

### Optional: scientific backends and testing

```bash
python -m pip install -e '.[neural,energy]'
python -m pip install -e '.[test]'
```

The declared neural and energy extras both install PyTorch. Actual GPU availability depends on your platform and installed PyTorch build; CPU use is supported by the underlying APIs. Not all exploratory experiments are part of the stable CLI.

## 4. First standalone session

Run `ml-lab ui` from the intended local work area and use the Data section to select a source. For a headless session:

```bash
ml-lab data inspect /path/to/datasets --output analysis/data/inventory.json
ml-lab data profile /path/to/datasets --output analysis/data/profile.json
```

For an XML directory:

```bash
ml-lab data xml-collection-inventory /path/to/xml_collection \
  --output analysis/data/xml_collection_inventory.json
ml-lab data xml-collection-compare /path/to/xml_collection \
  --output analysis/data/xml_collection_similarity.json
```

The web interface additionally supports the guided XML extraction process; it is not necessary to hand-write a flattened XML file before using the UI.

**Output handling:** CLI `--output` arguments are relative to the current working directory unless an absolute path is given. Many workflows default to `analysis/`. This is generated research output, not ML_Lab source. Keep outputs in your data/project work area rather than committing them to a source repository.

## 5. Install and use ML_Lab with PAH

PAH is a separate orchestrator. ML_Lab's package advertises:

- `pah.modules` entry point: `ml_lab.pah_integration:module_manifest`;
- `pah.runtimes` entry point: `ml_lab.pah_integration:runtime_adapter`.

Install both PAH and ML_Lab into the **Python environment used by the host**, following your PAH release's root-level `INSTALL.md`. Do not place ML_Lab's source inside PAH's `modules/` directory or edit PAH's installed module copies.

When the installed PAH version supports the multi-instance interface, its host can request a module-owned `process_launch_spec()`. ML_Lab then starts `python -m ml_lab.process_ui` with host-assigned process identity, port, and runtime paths. Each launched process has independently scoped profile/derived defaults and workbench-cookie identity; its experiment data remains ML_Lab-owned.

To verify availability, open PAH's module/instance manager and check whether ML_Lab is discoverable. PAH integration can provide centralized launching and process supervision, workspace context, and supported artifact discovery. It does **not** replace ML_Lab's experiment engine or guarantee write isolation when multiple instances point to the same project files.

> **Integration troubleshooting:** If PAH does not list ML_Lab, check that the host Python environment can import `ml_lab` and that package entry-point metadata was installed. If the module UI is unavailable, verify Flask and compatible PAH_Shared in that same environment. Do not initialize stale embedded Git submodules as an installation workaround.

## 6. Verify the installation

```bash
ml-lab --help
ml-lab data --help
ml-lab list-estimators
ml-lab list-rbms
ml-lab list-optimizers
```

For targeted automated tests, install `.[test]` and run the relevant tests from your checkout. Some tests require optional UI, neural, energy, or PAH_Shared dependencies; an unavailable extra is not equivalent to a failure of the base CLI.

## 7. Update, repair, and remove

To update from a newer verified standalone checkout, activate the intended Python environment and reinstall the source package:

```bash
python -m pip install -e .
```

Avoid mixing versions of ML_Lab, PAH, and PAH_Shared from unrelated releases. For setup failures, check the Python interpreter, package availability, optional extras, port conflicts, and permission to read input/write output paths.

Uninstalling the Python package does **not** delete project-local experiment databases, transformations, published artifacts, or generated analysis outputs. Back up research data and review its owning directory before deleting it.

## 8. Common problems

| Symptom | What to check |
| --- | --- |
| `ml-lab` command not found | Is the expected virtual environment active, and was ML_Lab installed there? |
| `No matching distribution found for pah-shared` | Supply a compatible local PAH_Shared source or wheel; the `ui` extra requires it. |
| Flask import failure | Install `.[ui]` or `.[flask]` in the active environment. |
| Port 5055 already in use | Choose another local `--port` or stop the other process. |
| Structural Uncertainty unavailable | Select an eligible source; verify structural contracts and required aligned observations. |
| XML exported table loses apparent nesting | Use verified XML lineage/collection artifacts or explicit header-path interpretation, not inferred ancestry. |
| CUDA/MPS unavailable | Confirm compatible PyTorch installation or run on CPU. |
| A different PAH instance shows another dataset | Check the selected ML_Lab project and the instance's own workspace context. |

For scientific workflows and interpretation, read [USER_MANUAL.md](USER_MANUAL.md). For an overview and quick start, see [README.md](README.md).

---

**Document author: Bryan Portillo.** The ML_Lab package is a standalone research application; PAH-related functionality is an optional integration.
