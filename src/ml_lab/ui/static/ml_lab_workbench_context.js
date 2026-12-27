/* Read-only, instance-scoped dataset context for the ML_Lab workflow rail.
   Context is descriptive only. It never activates data or disables tools. */
(() => {
  const node = document.querySelector('[data-mlwb-context-url]');
  if (!node || typeof window.fetch !== 'function') return;
  const url = node.getAttribute('data-mlwb-context-url');
  if (!url) return;

  const datasetPanel = document.querySelector('[data-mlwb-dataset-summary]');
  const datasetName = datasetPanel && datasetPanel.querySelector('[data-mlwb-dataset-name]');
  const datasetDetail = datasetPanel && datasetPanel.querySelector('[data-mlwb-dataset-detail]');
  const stages = new Map(Array.from(document.querySelectorAll('[data-mlwb-stage]'))
    .filter(item => item.dataset.mlwbStage)
    .map(item => [item.dataset.mlwbStage, item]));
  let latestRequest = 0;
  const requestTimeoutMs = 10000;

  function sourceName(path) {
    return String(path || '').split(/[\\/]/).filter(Boolean).pop() || 'selected dataset';
  }

  function displayStage(id, state, summary) {
    const item = stages.get(id);
    if (!item) return;
    item.dataset.state = state;
    const detail = item.querySelector('[data-mlwb-step-summary]');
    if (detail) {
      detail.textContent = summary;
      detail.title = summary;
    }
  }

  function displayUnavailable(message) {
    node.dataset.status = 'unavailable';
    node.textContent = message;
    node.title = '';
    if (datasetPanel && datasetName && datasetDetail) {
      datasetPanel.dataset.state = 'unknown';
      datasetName.textContent = 'Selection status unavailable';
      datasetName.removeAttribute('title');
      datasetDetail.textContent = 'The dataset check did not finish. Other tools remain available.';
      datasetPanel.setAttribute('aria-busy', 'false');
    }
    displayStage('data', 'ready', 'Open Data to choose or inspect a source');
    for (const id of ['profiling', 'representation', 'comparison']) {
      displayStage(id, 'unknown', 'Dataset status unavailable');
    }
    displayStage('tools', 'partial', 'Some tools are available without a dataset');
  }

  function displayContext(context) {
    const status = context && context.status;
    node.dataset.status = status || 'unknown';
    node.removeAttribute('title');
    if (datasetPanel) datasetPanel.setAttribute('aria-busy', 'false');

    if (status === 'ready' && context.active_dataset) {
      const dataset = context.active_dataset;
      const path = typeof dataset.path === 'string' ? dataset.path : '';
      const name = sourceName(path);
      const logical = context.logical_dataset;
      const structure = logical?.structural_status;
      const description = structure === 'verified_collection' ? ' · XML collection / main rows'
        : structure === 'unavailable' ? ' · hierarchy unavailable'
        : structure === 'header_encoded_hierarchy' ? ' · header-encoded hierarchy'
        : structure === 'ambiguous_headers' ? ' · choose header interpretation'
        : structure === 'flat_table' ? ' · table rows' : '';
      node.textContent = 'Active dataset: ' + name + ' · rev ' + context.experiment_revision + description;
      node.title = path + (logical?.manifest_path ? ' · ' + logical.manifest_path : '') +
        (logical?.error ? ' · ' + logical.error : '');

      if (datasetPanel && datasetName && datasetDetail) {
        datasetPanel.dataset.state = 'complete';
        datasetName.textContent = name;
        datasetName.title = path || name;
        const rows = Number.isFinite(dataset.rows) ? dataset.rows + ' rows' : 'Selected';
        const columns = Number.isFinite(dataset.columns) ? dataset.columns + ' columns' : '';
        datasetDetail.textContent = [rows, columns, 'verified selection'].filter(Boolean).join(' · ');
      }
      displayStage('data', 'complete', 'Selected · ' + name);
      displayStage('profiling', 'ready', 'Dataset selected · profile available');
      displayStage('representation', 'ready', 'Dataset selected · choose a method');
      displayStage('comparison', 'ready', 'Dataset selected · choose a comparison');
      displayStage('tools', 'partial', 'Dataset-linked and independent tools available');
      return;
    }

    if (status === 'stale') {
      node.textContent = 'Selected dataset changed — reselect it in Data';
      node.title = context.validation_error || '';
      if (datasetPanel && datasetName && datasetDetail) {
        datasetPanel.dataset.state = 'blocked';
        datasetName.textContent = 'Selected source changed';
        datasetName.removeAttribute('title');
        datasetDetail.textContent = 'Reselect a valid dataset in Data';
      }
      displayStage('data', 'ready', 'Source changed · select it again');
      for (const id of ['profiling', 'representation', 'comparison']) {
        displayStage(id, 'blocked', 'Reselect the changed dataset in Data');
      }
      displayStage('tools', 'partial', 'Some tools are available without a dataset');
      return;
    }

    node.textContent = 'No active workbench dataset';
    if (datasetPanel && datasetName && datasetDetail) {
      datasetPanel.dataset.state = 'ready';
      datasetName.textContent = 'No active dataset';
      datasetName.removeAttribute('title');
      datasetDetail.textContent = 'Choose a dataset in Data to bind the workflow';
    }
    displayStage('data', 'ready', 'Choose or inspect a dataset');
    for (const id of ['profiling', 'representation', 'comparison']) {
      displayStage(id, 'blocked', 'Select a dataset in Data first');
    }
    displayStage('tools', 'partial', 'Some tools are available without a dataset');
  }

  function markStaleForms(context) {
    const generation = context && context.generation;
    const active = context && context.status === 'ready' ? context.active_dataset : null;
    document.querySelectorAll('[data-mlwb-structured-view-generation]').forEach(banner => {
      if (banner.dataset?.mlwbStructuredViewGeneration === undefined) return;
      const expectedBinding = banner.dataset.mlwbStructuredViewBinding;
      const stale = String(generation) !== banner.dataset.mlwbStructuredViewGeneration ||
        (expectedBinding && context.structured_view_binding !== expectedBinding);
      banner.hidden = !stale;
      // Pause only source-bound controls, not the file picker or recovery links.
      // Do not toggle individual disabled flags owned by scientific controllers.
      if (expectedBinding) document.querySelectorAll('[data-mlwb-structured-controls]').forEach(panel => {
        panel.inert = !!stale;
      });
    });
    const forms = document.querySelectorAll('form input[name="expected_generation"]');
    forms.forEach(input => {
      const form = input.form;
      if (!form) return;
      const original = input.value;
      const source = form.querySelector('input[name="source_sha256"]');
      // Dataset selection intentionally previews a different source; compare
      // only the generation, not the candidate's fingerprint.
      const selectingDataset = !!form.querySelector('input[name="source_dataset_id"]');
      const stale = String(generation) !== String(original) ||
        (!selectingDataset && source && (!active || source.value !== active.sha256));
      let warning = form.querySelector('[data-mlwb-stale-warning]');
      if (stale && !warning) {
        warning = document.createElement('div');
        warning.className = 'mlwb-context-warning';
        warning.setAttribute('role', 'alert');
        warning.setAttribute('data-mlwb-stale-warning', '');
        const message = document.createElement('span');
        message.textContent = 'The workbench dataset or revision changed since this form was opened. ' +
          'Reload this view before submitting. Unsaved edits will be lost.';
        const link = document.createElement('a');
        link.href = window.location.href;
        link.textContent = ' Reload current view';
        warning.appendChild(message);
        warning.appendChild(link);
        form.insertBefore(warning, form.firstChild);
      }
      if (warning) warning.hidden = !stale;
    });
  }

  async function refreshContext() {
    if (document.visibilityState === 'hidden') return;
    const seq = ++latestRequest;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), requestTimeoutMs);
    try {
      const response = await window.fetch(url, {
        credentials: 'same-origin',
        cache: 'no-store',
        headers: {'Accept': 'application/json'},
        signal: controller.signal,
      });
      if (!response.ok) throw new Error('Context request failed');
      const context = await response.json();
      if (seq !== latestRequest) return;
      displayContext(context);
      if (typeof context.generation === 'number') markStaleForms(context);
    } catch (_) {
      if (seq !== latestRequest) return;
      displayUnavailable(controller.signal.aborted
        ? 'Dataset check timed out — other tools remain available'
        : 'Dataset status unavailable — other tools remain available');
    } finally {
      window.clearTimeout(timer);
    }
  }

  refreshContext();
  document.addEventListener('mlwb:xml-view', refreshContext);
  window.addEventListener('pageshow', event => { if (event.persisted) refreshContext(); });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') refreshContext();
  });
})();
