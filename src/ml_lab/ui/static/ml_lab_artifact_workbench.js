(() => {
  'use strict';
  const root = document.querySelector('[data-awb-url]');
  if (!root) return;
  const $ = key => root.querySelector('[data-awb-' + key + ']');
  const status = $('status');
  let state = null;
  let busy = false;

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

    const checkpoints = $('checkpoint-select');
    checkpoints.replaceChildren();
    option(checkpoints, '', 'Choose a checkpoint', !selection.selected_checkpoint);
    for (const checkpoint of data.checkpoints || []) {
      const label = checkpoint.label + ' · ' + checkpoint.path;
      option(checkpoints, checkpoint.id, label,
        checkpoint.id === selection.selected_checkpoint);
    }

    const branches = $('branch-select');
    branches.replaceChildren();
    option(branches, '', 'Choose a branch', !data.selected_branch);
    for (const branch of data.branches || []) {
      option(branches, branch.tip_id, branch.label,
        branch.tip_id === data.selected_branch);
    }

    const history = $('history');
    history.replaceChildren();
    for (const checkpoint of data.history || []) {
      const item = document.createElement('li');
      const heading = document.createElement('strong');
      heading.textContent = checkpoint.label;
      const detail = document.createElement('small');
      let description = 'Saved file checkpoint';
      if (checkpoint.operation_kind === 'tabular_transform') {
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

  root.addEventListener('change', event => {
    if (event.target.matches('[data-awb-checkpoint-select]') && event.target.value) {
      send({action: 'select', checkpoint_id: event.target.value});
    } else if (event.target.matches('[data-awb-branch-select]') && event.target.value) {
      send({action: 'select_branch', checkpoint_id: event.target.value});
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
      send({action, label: $('label').value});
    } else {
      send({action});
    }
  });

  send();
})();
