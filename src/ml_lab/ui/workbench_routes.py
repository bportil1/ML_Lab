"""Instance-scoped workbench routes, kept separate from the large UI blueprint.

Only opaque instance identity is stored in the browser; dataset selections stay
in this project's ExperimentStore SQLite database.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from flask import Blueprint, g, jsonify, request, render_template, redirect, url_for


def install_workbench_routes(
    blueprint: Blueprint, *, name: str, project_root: Path,
    cookie_scope: str | None = None,
):
    """Install workbench HTTP endpoints and return a context reader for pages."""
    # Browsers share cookies across localhost ports. Independent process UIs
    # must not reuse the same workbench cookie when they share a project root.
    # Keep the original cookie name unchanged for legacy/standalone hosting.
    cookie_identity = f"{name}:{project_root}"
    if cookie_scope:
        cookie_identity += f":{cookie_scope}"
    cookie_name = "ml_lab_workbench_" + hashlib.sha256(
        cookie_identity.encode("utf-8")
    ).hexdigest()[:20]
    blueprint.ml_lab_data_path_entrypoint = True

    def current_data_path_mode():
        identifier = getattr(g, "ml_lab_workbench_instance_id", None) or request.cookies.get(cookie_name, "")
        if not identifier:
            return None
        from .data_path_modes import get_data_path_mode
        return get_data_path_mode(project_root, identifier)

    blueprint.ml_lab_data_path_reader = current_data_path_mode

    def workbench_context(store=None):
        from ml_lab.experiments import (
            ExperimentStore, WorkbenchInstanceNotFound,
            create_workbench_instance, get_workbench_instance,
        )

        store = store if store is not None else ExperimentStore(project_root)
        identifier = getattr(g, "ml_lab_workbench_instance_id", None) or request.cookies.get(cookie_name, "")
        try:
            context = get_workbench_instance(store, identifier)
        except WorkbenchInstanceNotFound:
            context = create_workbench_instance(store)
        g.ml_lab_workbench_instance_id = context["instance_id"]
        return context

    def activate_generated_dataset(path, *, expected_generation: int):
        """Pin an explicitly materialized local table in this browser instance.

        Producing a dataset is the user's selection action.  The generation
        guard prevents a slow export from overriding a newer tab selection.
        No existing experiment is rewritten and no training starts.
        """
        from ml_lab.experiments import (
            ExperimentStore, WorkbenchConflict, describe_selection,
            select_workbench_dataset,
        )
        store = ExperimentStore(project_root)
        current = workbench_context(store)
        if current["generation"] != expected_generation:
            raise WorkbenchConflict("The active dataset changed during export; use the selection link to choose this output")
        selected = describe_selection(store, path)
        active = current.get("active_dataset")
        if active and active.get("collection_manifest") == selected.get("collection_manifest") and active.get("matrix_manifest") == selected.get("matrix_manifest") and all(active[key] == selected[key] for key in
                          ("path", "dataset_id", "sha256", "provenance", "column_names")):
            # Preserve an intentionally customized feature/target selection
            # when the output identity and provenance have not changed.
            return current
        return select_workbench_dataset(
            store, current["instance_id"], path,
            expected_generation=expected_generation,
        )

    def activate_selected_experiment(experiment_id: str, revision: int, *, expected_generation: int):
        """Make an explicitly chosen experiment revision the active dataset.

        Unlike activation of a freshly materialized file, this must not create
        another experiment or discard the user's selected feature/target split.
        """
        from ml_lab.experiments import (
            ExperimentStore, WorkbenchConflict, activate_workbench_experiment,
        )
        store = ExperimentStore(project_root)
        current = workbench_context(store)
        if current["generation"] != expected_generation:
            raise WorkbenchConflict("Workbench dataset changed while selecting the experiment")
        if (current["status"] == "ready" and current["experiment_id"] == experiment_id
                and current["experiment_revision"] == revision):
            return current
        return activate_workbench_experiment(
            store, current["instance_id"], experiment_id,
            revision=revision, expected_generation=expected_generation,
        )

    # The legacy route registrations share this Blueprint, but do not import
    # Flask-independent experiment code or carry a second cookie identity.
    blueprint.ml_lab_workbench_reader = workbench_context
    blueprint.ml_lab_activate_generated_dataset = activate_generated_dataset
    blueprint.ml_lab_activate_selected_experiment = activate_selected_experiment

    @blueprint.after_request
    def workbench_cookie(response):
        identifier = getattr(g, "ml_lab_workbench_instance_id", None)
        if identifier is not None:
            response.set_cookie(
                cookie_name, identifier, httponly=True, samesite="Lax",
                path=url_for(request.blueprint + ".index"),
            )
        return response

    @blueprint.post("/workbench/new-workflow")
    def workbench_new_workflow():
        """Start a clean per-instance workflow without clearing saved state."""
        from ml_lab.experiments import ExperimentStore, create_workbench_instance

        store = ExperimentStore(project_root)
        # Existing rows and per-instance intake state remain untouched. Avoid
        # revalidating a potentially large active source while switching away.
        new_context = create_workbench_instance(store)
        g.ml_lab_workbench_instance_id = new_context["instance_id"]
        return redirect(url_for(request.blueprint + ".workbench_data_path"))

    @blueprint.get("/workbench/saved-workflows")
    def workbench_saved_workflows():
        from ml_lab import __version__
        from ml_lab.experiments import ExperimentStore, list_workbench_instances

        sessions = list_workbench_instances(ExperimentStore(project_root))
        current_id = getattr(g, "ml_lab_workbench_instance_id", None) or request.cookies.get(cookie_name, "")
        return render_template(
            "ml_lab_ui/workbench_saved_workflows.html", version=__version__,
            sessions=sessions, current_instance_id=current_id,
            error=request.args.get("error"),
        )

    @blueprint.post("/workbench/resume-workflow")
    def workbench_resume_workflow():
        from ml_lab.experiments import (
            ExperimentStore, WorkbenchInstanceError, get_workbench_instance,
        )
        from .data_path_modes import get_data_path_mode

        identifier = request.form.get("instance_id", "")
        store = ExperimentStore(project_root)
        try:
            get_workbench_instance(store, identifier)
        except WorkbenchInstanceError as exc:
            return redirect(url_for(request.blueprint + ".workbench_saved_workflows",
                                    error=str(exc)))
        g.ml_lab_workbench_instance_id = identifier
        if get_data_path_mode(project_root, identifier):
            return redirect(url_for(request.blueprint + ".workbench_intake", step="source"))
        return redirect(url_for(request.blueprint + ".workbench_data_path"))

    @blueprint.route("/workbench/data-path", methods=["GET", "POST"])
    def workbench_data_path():
        from ml_lab import __version__
        from ml_lab.experiments import ExperimentStore
        from .data_path_modes import DATA_PATH_MODES, get_data_path_mode, set_data_path_mode

        store = ExperimentStore(project_root)
        context = workbench_context(store)
        error = None
        if request.method == "POST":
            try:
                mode = set_data_path_mode(project_root, context["instance_id"],
                                          request.form.get("mode", ""))
            except ValueError as exc:
                error = str(exc)
            else:
                return redirect(url_for(request.blueprint + ".workbench_intake"))
        selected_mode = get_data_path_mode(project_root, context["instance_id"])
        return render_template(
            "ml_lab_ui/workbench_data_path.html", version=__version__,
            data_path_modes=DATA_PATH_MODES, selected_mode=selected_mode, error=error,
        ), (400 if error else 200)

    @blueprint.route("/workbench/intake", methods=["GET", "POST"])
    def workbench_intake():
        """Select and review sources using only the declared data path.

        This first intake screen stores project-relative paths and compact
        inspection summaries in the local workbench database. It never
        activates a dataset or changes the user's selected workflow mode.
        """
        from ml_lab import __version__
        from .data_path_modes import data_path_mode_record, get_data_path_mode
        from .data_intake_draft import (
            existing_dataset_sources, get_intake_draft, inspect_declared_sources, verify_intake_draft,
            save_intake_draft,
        )

        context = workbench_context()
        mode = get_data_path_mode(project_root, context["instance_id"])
        mode_record = data_path_mode_record(mode)
        if mode_record is None:
            return redirect(url_for(request.blueprint + ".workbench_data_path"))
        step = request.args.get("step", "source")
        if step not in {"source", "review", "structure", "profile"}:
            return redirect(url_for(request.blueprint + ".workbench_intake"))
        draft = get_intake_draft(project_root, context["instance_id"])

        if step == "profile":
            from .data_intake_profile import (
                build_intake_profile, get_intake_profile,
                save_intake_profile, verify_intake_profile,
            )
            from .data_intake_structure import (
                get_intake_structure, verify_intake_structure,
            )
            if draft is None or draft.get("mode") != mode:
                return redirect(url_for(request.blueprint + ".workbench_intake"))
            error = None
            status = 200
            profile = None
            structure = None
            try:
                verify_intake_draft(project_root, draft)
                saved_structure = get_intake_structure(project_root, context["instance_id"])
                structure = verify_intake_structure(draft, saved_structure, mode)
                if structure is None:
                    return redirect(url_for(request.blueprint + ".workbench_intake",
                                            step="structure"))
                if mode == "related_files" and (
                        not structure.get("primary_source") or
                        len(structure.get("relation_mappings", [])) != len(structure.get("sources", [])) - 1):
                    return redirect(url_for(request.blueprint + ".workbench_intake",
                                            step="structure"))
                if request.method == "POST":
                    profile = build_intake_profile(project_root, mode, draft, structure)
                    save_intake_profile(project_root, context["instance_id"],
                                        profile, structure)
                    return redirect(url_for(request.blueprint + ".workbench_intake",
                                            step="profile", saved="1"))
                stored = get_intake_profile(project_root, context["instance_id"])
                profile = verify_intake_profile(structure, stored, mode)
            except (OSError, TypeError, ValueError) as exc:
                error = str(exc)
                status = 400 if request.method == "POST" else 409
                profile = None
            return render_template(
                "ml_lab_ui/workbench_intake_profile.html", version=__version__,
                mode=mode, mode_record=mode_record, draft=draft,
                structure=structure, profile=profile, error=error,
                saved_notice=request.args.get("saved") == "1" and profile is not None,
            ), status

        if step == "structure":
            from .data_intake_structure import (
                choose_relation_primary, get_intake_structure, inspect_structure_options,
                save_intake_structure, select_intake_structure,
                select_relation_keys, verify_intake_structure,
            )
            if draft is None or draft.get("mode") != mode:
                return redirect(url_for(request.blueprint + ".workbench_intake"))
            error = None
            status = 200
            options = []
            structure = None
            saved = get_intake_structure(project_root, context["instance_id"])
            try:
                verify_intake_draft(project_root, draft)
                options = inspect_structure_options(project_root, draft)
                if request.method == "POST":
                    action = request.form.get("action", "save_structure")
                    if action in {"choose_relation_primary", "save_relation_keys"}:
                        structure = verify_intake_structure(draft, saved, mode)
                        if structure is None:
                            raise ValueError("Save source structure choices before mapping related files.")
                        if action == "choose_relation_primary":
                            structure = choose_relation_primary(
                                structure, request.form.get("primary_source", ""),
                            )
                        else:
                            structure = select_relation_keys(structure, request.form.to_dict())
                    else:
                        structure = select_intake_structure(
                            project_root, mode, draft, request.form.to_dict(),
                        )
                    save_intake_structure(project_root, context["instance_id"], structure)
                    return redirect(url_for(request.blueprint + ".workbench_intake",
                                            step="structure", saved="1"))
                structure = verify_intake_structure(draft, saved, mode)
            except (OSError, TypeError, ValueError) as exc:
                error = str(exc)
                status = 409 if request.method == "GET" else 400
                if "changed" in error.casefold():
                    structure = None
            return render_template(
                "ml_lab_ui/workbench_intake_structure.html", version=__version__,
                mode=mode, mode_record=mode_record, draft=draft,
                options=options, structure=structure, error=error,
                submitted=request.form.to_dict() if request.method == "POST" else {},
                saved_notice=request.args.get("saved") == "1" and structure is not None,
                project_root=str(project_root),
            ), status

        error = None
        status = 200
        submitted_paths = ""
        existing_sources = []

        if request.method == "POST":
            submitted_paths = request.form.get("source_paths", "")
            try:
                summaries = inspect_declared_sources(
                    project_root, mode, submitted_paths,
                )
                save_intake_draft(
                    project_root, context["instance_id"], mode, summaries,
                )
            except (OSError, TypeError, ValueError) as exc:
                error = str(exc)
                status = 400
            else:
                return redirect(url_for(request.blueprint + ".workbench_intake",
                                        step="review"))
        elif step == "review":
            if draft is None or draft.get("mode") != mode:
                return redirect(url_for(request.blueprint + ".workbench_intake"))
            try:
                verify_intake_draft(project_root, draft)
            except (OSError, TypeError, ValueError) as exc:
                error = str(exc)
                status = 409
                draft = None
        else:
            submitted_paths = request.args.get("source_path", "").strip()
            if request.args.get("show_existing") == "1":
                try:
                    existing_sources = existing_dataset_sources(project_root, context, mode)
                except (OSError, TypeError, ValueError) as exc:
                    error = f"Existing dataset list is unavailable: {exc}"

        if draft and draft.get("mode") == mode and not submitted_paths:
            submitted_paths = "\n".join(item["path"] for item in draft["sources"])
        return render_template(
            "ml_lab_ui/workbench_intake.html", version=__version__,
            mode=mode, mode_record=mode_record, step=step, draft=draft,
            submitted_paths=submitted_paths, existing_sources=existing_sources,
            error=error,
            project_root=str(project_root),
        ), status

    @blueprint.get("/workbench/matrix")
    def workbench_open_matrix():
        """Open a signed, read-only source matrix after explicit intake review."""
        from ml_lab import __version__
        from ml_lab.data import inspect_file
        from .data_path_modes import data_path_mode_record, get_data_path_mode
        from .data_intake_draft import get_intake_draft, verify_intake_draft
        from .data_intake_profile import get_intake_profile, verify_intake_profile
        from .data_intake_structure import get_intake_structure, verify_intake_structure

        context = workbench_context()
        mode = get_data_path_mode(project_root, context["instance_id"])
        mode_record = data_path_mode_record(mode)
        draft = get_intake_draft(project_root, context["instance_id"])
        saved = get_intake_structure(project_root, context["instance_id"])
        structure = verify_intake_structure(draft, saved, mode) if draft else None
        if mode_record is None or draft is None or structure is None:
            return redirect(url_for(request.blueprint + ".workbench_data_path"))
        try:
            verify_intake_draft(project_root, draft)
        except (OSError, TypeError, ValueError):
            return redirect(url_for(request.blueprint + ".workbench_intake", step="source"))

        if mode == "native_hierarchical":
            return render_template(
                "ml_lab_ui/workbench_native_matrix_pending.html", version=__version__,
                mode=mode, mode_record=mode_record, draft=draft, structure=structure,
            )
        if mode == "related_files" and (
                not structure.get("primary_source") or
                len(structure.get("relation_mappings", [])) != len(structure.get("sources", [])) - 1):
            return redirect(url_for(request.blueprint + ".workbench_intake", step="structure"))
        profile_record = get_intake_profile(project_root, context["instance_id"])
        profile = verify_intake_profile(structure, profile_record, mode)
        if profile is None:
            return redirect(url_for(request.blueprint + ".workbench_intake", step="profile"))

        primary_path = structure.get("primary_source") if mode == "related_files" else None
        selected = next((item for item in structure["sources"]
                         if primary_path is None or item["relative_path"] == primary_path), None)
        if selected is None or selected.get("kind") != "table":
            return redirect(url_for(request.blueprint + ".workbench_intake", step="structure"))
        header_mode = selected.get("header_mode")
        if header_mode not in {"present", "absent"}:
            return redirect(url_for(request.blueprint + ".workbench_intake", step="structure"))
        try:
            record = inspect_file(selected["path"], root=project_root,
                                  header_mode=header_mode)
            if record.sha256 != selected["source_sha256"]:
                raise ValueError("Source changed after intake. Review it again before opening the matrix.")
            if record.parse_status != "parsed" or record.malformed_row_count:
                raise ValueError("The selected table has malformed or incomplete rows. Resolve those before opening the working matrix.")
            signer = getattr(blueprint, "ml_lab_path_signer", None)
            if not callable(signer):
                raise ValueError("The signed local source viewer is unavailable in this UI mount.")
        except (OSError, TypeError, ValueError) as exc:
            return render_template(
                "ml_lab_ui/workbench_intake_matrix_error.html", version=__version__,
                error=str(exc), source=selected, mode_record=mode_record,
                back_url=url_for(request.blueprint + ".workbench_intake", step="profile"),
            ), 409

        token = signer(selected["path"])
        return redirect(url_for(
            request.blueprint + ".matrix_editor", token=token,
            header_mode=header_mode, guided="1", intake_mode=mode,
            intake_layout=selected.get("layout", "flat"),
            primary_path=selected["relative_path"],
            related_count=max(0, len(structure.get("sources", [])) - 1),
        ))

    @blueprint.get("/api/workbench/context")
    def workbench_context_api():
        """Get the active pinned dataset, revalidating its source before use."""
        from ml_lab.experiments import ExperimentStore
        from .active_logical_dataset import logical_summary, load_view, view_binding
        store = ExperimentStore(project_root)
        context = workbench_context(store)
        return jsonify({**context, "logical_dataset": logical_summary(project_root, context),
                        "structured_view_binding": view_binding(context, load_view(store, context))})

    @blueprint.get("/api/workbench/preflight")
    def workbench_preflight_api():
        """Artifact-derived readiness and verified existing datasets, read only.

        pyPIQUE's workflow inventory inspired this status endpoint: it checks
        saved outputs before suggesting any new computation. Reuse requires
        the existing explicit, fingerprint-verified activation endpoint.
        """
        from ml_lab.experiments import ExperimentStore, ExperimentStoreError
        from ml_lab.experiments.workbench_preflight import inspect_existing_work

        try:
            store = ExperimentStore(project_root)
            result = inspect_existing_work(store, workbench_context(store))
        except (ExperimentStoreError, OSError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        for item in result["saved"]:
            if item["status"] in {"ready", "found"}:
                item["url"] = url_for(request.blueprint + ".workbench_activate_experiment",
                    experiment_id=item["experiment_id"], revision=item["revision"])
        for item in result["derived"]:
            item["url"] = url_for(request.blueprint + ".workbench_select_file", path=item["path"])
        for run in result["recent_runs"]:
            run["url"] = url_for(request.blueprint + ".experiment_model_run_view", run_id=run["run_id"])
        return jsonify(result)

    @blueprint.post("/api/workbench/context/activate")
    def workbench_activate_api():
        from ml_lab.experiments import (
            ExperimentStore, ExperimentStoreError, WorkbenchConflict,
            activate_workbench_experiment, get_workbench_instance,
        )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        try:
            context = workbench_context()
            updated = activate_workbench_experiment(
                ExperimentStore(project_root), context["instance_id"],
                payload.get("experiment_id"),
                expected_generation=payload.get("expected_generation"),
                revision=payload.get("revision"),
            )
        except WorkbenchConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except ExperimentStoreError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(updated)

    @blueprint.post("/api/workbench/context/clear")
    def workbench_clear_api():
        from ml_lab.experiments import (
            ExperimentStore, ExperimentStoreError, WorkbenchConflict,
            clear_workbench_dataset,
        )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        try:
            context = workbench_context()
            updated = clear_workbench_dataset(
                ExperimentStore(project_root), context["instance_id"],
                expected_generation=payload.get("expected_generation"),
            )
        except WorkbenchConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except ExperimentStoreError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(updated)

    @blueprint.route("/workbench/dataset/select-file", methods=["GET", "POST"])
    def workbench_select_file():
        """Explicitly pin a verified project-local CSV/TSV to this instance.

        The read-only GET does not change state. POST checks both the file
        fingerprint and optimistic instance generation before creating any
        experiment revision; previous selections remain archived.
        """
        from ml_lab import __version__
        from ml_lab.experiments import (
            DatasetSelectionError, ExperimentStore, ExperimentStoreError,
            WorkbenchConflict, describe_selection, select_workbench_dataset,
        )

        from ml_lab.experiments.datasets import automatic_predictor_metadata

        values = request.form if request.method == "POST" else request.args
        path = values.get("path", "").strip()
        context = workbench_context()
        preview = None
        updated = None
        error = None
        status = 200
        if not path:
            error = "Select an existing project-local CSV or TSV."
            status = 400
        else:
            try:
                store = ExperimentStore(project_root)
                preview = describe_selection(store, path)
                if request.method == "POST":
                    raw_generation = request.form.get("expected_generation", "")
                    if not raw_generation.isdecimal():
                        raise DatasetSelectionError("Reload the form to confirm the current instance generation")
                    expected = int(raw_generation)
                    if (request.form.get("source_sha256", "") != preview["sha256"]
                            or request.form.get("source_dataset_id", "") != preview["dataset_id"]):
                        raise DatasetSelectionError("Dataset changed since the form was opened; reload it")
                    features = request.form.getlist("features")
                    targets = request.form.getlist("targets")
                    updated = select_workbench_dataset(
                        store, context["instance_id"], path,
                        expected_generation=expected,
                        feature_columns=features, target_columns=targets,
                        experiment_name=(request.form.get("experiment_name", "").strip() or None),
                    )
                    context = updated
            except WorkbenchConflict as exc:
                error, status = str(exc), 409
            except (ExperimentStoreError, OSError, ValueError, TypeError) as exc:
                error, status = str(exc), 400
        return render_template(
            "ml_lab_ui/workbench_dataset_select.html", version=__version__,
            source_path=path, context=context, preview=preview,
            metadata_columns=automatic_predictor_metadata(project_root / preview["path"]) if preview else (),
            updated=updated, error=error,
        ), status

    @blueprint.route("/workbench/experiment/activate", methods=["GET", "POST"])
    def workbench_activate_experiment():
        """Explicit, verified handoff of a saved experiment to the five-tab UI.

        A GET previews a revision and never switches datasets. A POST pins the
        *existing* revision in this browser instance after provenance checks
        and an optimistic generation comparison. Old experiments/runs stay put.
        """
        from ml_lab import __version__
        from ml_lab.experiments import (
            ExperimentStore, ExperimentStoreError, WorkbenchConflict,
            activate_workbench_experiment, get_workbench_instance,
        )
        from ml_lab.experiments.datasets import verify_selection

        values = request.form if request.method == "POST" else request.args
        experiment_id = values.get("experiment_id", "").strip()
        raw_revision = values.get("revision", "")
        context = workbench_context()
        experiment, verified, error, activated = None, False, None, False
        status = 200
        try:
            if not experiment_id:
                raise ValueError("Choose a saved experiment from General ML Tools")
            if raw_revision and (not raw_revision.isdecimal() or int(raw_revision) < 1):
                raise ValueError("Revision must be a positive integer")
            if request.method == "POST" and not raw_revision:
                raise ValueError("An explicit experiment revision is required")
            store = ExperimentStore(project_root)
            experiment = store.get_experiment(
                experiment_id, revision=int(raw_revision) if raw_revision else None,
            )
            # Even the preview does not represent stale paths as available.
            verify_selection(store, experiment["dataset_ref"])
            verified = True
            if request.method == "POST":
                generation = values.get("expected_generation", "")
                if not generation.isdecimal():
                    raise WorkbenchConflict("Workbench changed; reload before activating a saved experiment")
                if int(generation) != context["generation"]:
                    raise WorkbenchConflict("Workbench context changed; reload before activating")
                if (context["experiment_id"] == experiment_id
                        and context["experiment_revision"] == experiment["revision"]):
                    # Idempotent confirmation is a read, not a generation
                    # increment. Recheck the DB in case another tab switched.
                    latest = get_workbench_instance(store, context["instance_id"])
                    if (latest["generation"] != context["generation"]
                            or latest["status"] != "ready"
                            or latest["experiment_id"] != experiment_id
                            or latest["experiment_revision"] != experiment["revision"]):
                        raise WorkbenchConflict("Workbench context changed; reload before activating")
                    context = latest
                else:
                    context = activate_workbench_experiment(
                        store, context["instance_id"], experiment_id,
                        revision=experiment["revision"], expected_generation=int(generation),
                    )
                activated = True
        except WorkbenchConflict as exc:
            error, status = str(exc), 409
        except (ExperimentStoreError, OSError, ValueError, TypeError) as exc:
            error, status = str(exc), 400
        return render_template(
            "ml_lab_ui/workbench_experiment_activate.html",
            version=__version__, context=context, experiment=experiment,
            verified=verified, error=error, activated=activated,
        ), status

    return workbench_context
