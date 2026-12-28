(() => {
  'use strict';
  const root = document.querySelector('[data-awb-url]');
  if (!root) return;
  const $ = key => root.querySelector('[data-awb-' + key + ']');
  const status = $('status');
  let state = null;
  let busy = false;
  let inspectedTestCheckpoint = null;

  function option(select, value, label, selected) {
    const item = document.createElement('option');
    item.value = value;
    item.textContent = label;
    item.selected = Boolean(selected);
    select.append(item);
  }

  function draw(data) {
    state = data;
    const selection = data.selection || {};
    const rootPath = data.root || '';
    $('root').textContent = rootPath;
    $('path').value = selection.selected_path || '';
    $('selected').textContent = selection.selected_path
      ? rootPath + '/' + selection.selected_path : 'No file selected';
    $('input').textContent = selection.input_path
      ? rootPath + '/' + selection.input_path : 'No input bound';

    const launch = $('launch');
    launch.hidden = !selection.input_path;
    launch.href = data.transform_url || '#';

    const byId = new Map((data.checkpoints || []).map(item => [item.id, item]));
    if (!byId.has(inspectedTestCheckpoint)) inspectedTestCheckpoint = null;
    const inspected = inspectedTestCheckpoint || selection.selected_checkpoint;
    const open = $('test-open');
    open.hidden = !inspectedTestCheckpoint;
    if (inspectedTestCheckpoint) {
      const url = new URL(root.dataset.awbTestOpenUrl, window.location.href);
      url.searchParams.set('checkpoint_id', inspectedTestCheckpoint);
      open.href = url.href;
    }
    const checkpoints = $('checkpoint-select');
    checkpoints.replaceChildren();
    option(checkpoints, '', 'Choose a checkpoint', !inspected);
    for (const checkpoint of data.checkpoints || []) {
      const label = checkpoint.label + ' · ' + checkpoint.path;
      option(checkpoints, checkpoint.id, label,
        checkpoint.id === inspected);
    }

    const branches = $('branch-select');
    branches.replaceChildren();
    option(branches, '', 'Choose a branch', !data.selected_branch);
    for (const branch of data.branches || []) {
      option(branches, branch.tip_id, branch.label,
        branch.tip_id === (inspectedTestCheckpoint || data.selected_branch));
    }

    const history = $('history');
    history.replaceChildren();
    let selectedHistory = data.history || [];
    if (inspectedTestCheckpoint) {
      selectedHistory = [];
      const seen = new Set();
      let current = byId.get(inspectedTestCheckpoint);
      while (current && !seen.has(current.id)) {
        seen.add(current.id); selectedHistory.unshift(current); current = byId.get(current.parent_id);
      }
    }
    for (const checkpoint of selectedHistory) {
      const item = document.createElement('li');
      const heading = document.createElement('strong');
      heading.textContent = checkpoint.label;
      const detail = document.createElement('small');
      let description = 'Saved file checkpoint';
      if (checkpoint.operation_kind === 'structured_test_network') {
        description = 'Structured test network · Source: ' + (checkpoint.input_path || 'unknown');
      } else if (checkpoint.operation_kind === 'tabular_transform') {
        try {
          const record = JSON.parse(checkpoint.operation_json || '{}');
          const names = (record.operations || []).map(operation => operation.type).filter(Boolean);
          description = 'Applied ' + (names.length ? names.join(' → ') : 'tabular transformation');
          if (record.summary && Number.isFinite(record.summary.rows_before) &&
              Number.isFinite(record.summary.rows_after)) {
            description += ' · ' + record.summary.rows_before + ' → ' +
              record.summary.rows_after + ' rows';
          }
          if (record.manifest_path) description += ' · Manifest: ' + record.manifest_path;
        } catch (_) {
          description = 'Tabular transformation recorded';
        }
      }
      detail.textContent = description + ' · Output: ' + checkpoint.path +
        (checkpoint.created_at ? ' · ' + checkpoint.created_at : '');
      item.append(heading, detail);
      history.append(item);
    }
    if (!history.children.length) {
      const item = document.createElement('li');
      item.textContent = 'Select a checkpoint to view its saved history.';
      history.append(item);
    }
  }

  async function send(payload) {
    if (busy) return;
    busy = true;
    root.setAttribute('aria-busy', 'true');
    root.querySelectorAll('button, select').forEach(control => { control.disabled = true; });
    status.textContent = payload ? 'Updating workbench…' : 'Loading workbench…';
    try {
      const response = await fetch(root.dataset.awbUrl, payload ? {
        method: 'POST', credentials: 'same-origin',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
      } : {credentials: 'same-origin', cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Workbench unavailable');
      draw(data);
      status.textContent = '';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      busy = false;
      root.removeAttribute('aria-busy');
      root.querySelectorAll('button, select').forEach(control => { control.disabled = false; });
    }
  }

  function selectCheckpoint(id, branch = false) {
    const checkpoint = (state?.checkpoints || []).find(item => item.id === id);
    if (checkpoint?.operation_kind === 'structured_test_network') {
      inspectedTestCheckpoint = id;
      draw(state);
      status.textContent = 'Checkpoint inspected. The selected file and operation input are unchanged.';
    } else {
      inspectedTestCheckpoint = null;
      send({action: branch ? 'select_branch' : 'select', checkpoint_id: id});
    }
  }

  root.addEventListener('change', event => {
    if (event.target.matches('[data-awb-checkpoint-select]') && event.target.value) {
      selectCheckpoint(event.target.value);
    } else if (event.target.matches('[data-awb-branch-select]') && event.target.value) {
      selectCheckpoint(event.target.value, true);
    }
  });

  root.addEventListener('click', event => {
    const button = event.target.closest('[data-awb-action]');
    if (!button) return;
    const action = button.dataset.awbAction;
    if (action === 'active') {
      if (!state?.active_path) { status.textContent = 'No active dataset is available.'; return; }
      send({action: 'select', path: state.active_path});
    } else if (action === 'select') {
      send({action, path: $('path').value});
    } else if (action === 'checkpoint') {
      if (inspectedTestCheckpoint) {
        status.textContent = 'Open the test network to save a branch with its relationship rules.';
        return;
      }
      send({action, label: $('label').value});
    } else {
      send({action});
    }
  });

  send();
})();
