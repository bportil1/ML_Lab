(() => {
  'use strict';
  const root = document.querySelector('[data-awb-url]');
  if (!root) return;
  const $ = key => root.querySelector('[data-awb-' + key + ']');
  const disclosure = $('disclosure');
  const status = $('status');
  const key = 'ml-lab.awb.open.' + document.body.dataset.workspaceScope;
  let state = null, busy = false;
  try { disclosure.open = localStorage.getItem(key) === 'true'; } catch (_) {}
  function draw(data) {
    state = data;
    const s = data.selection || {};
    $('selected').textContent = s.selected_path ? data.root + '/' + s.selected_path : 'No file selected';
    $('input').textContent = s.input_path ? data.root + '/' + s.input_path : 'No input bound';
    const launch = $('launch');
    launch.hidden = !s.input_path;
    launch.href = data.transform_url;
    const list = $('checkpoints');
    list.replaceChildren();
    for (const cp of data.checkpoints) {
      const row = document.createElement('div');
      row.className = 'mlwb-awb-checkpoint';
      const label = document.createElement('strong');
      label.textContent = cp.label;
      const path = document.createElement('small');
      path.textContent = data.root + '/' + cp.path;
      const parent = document.createElement('small');
      parent.textContent = cp.parent_id ? 'Parent: ' + cp.parent_id : 'Root checkpoint';
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = 'Select checkpoint';
      button.addEventListener('click', () => send({action:'select', checkpoint_id:cp.id}));
      row.append(label, path, parent, button); list.append(row);
    }
    if (!data.checkpoints.length) list.textContent = 'No checkpoints saved.';
  }
  async function send(payload) {
    if (busy) return;
    busy = true;
    status.textContent = payload ? 'Updating workbench…' : 'Loading workbench…';
    try {
      const response = await fetch(root.dataset.awbUrl, payload ? {
        method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(payload)
      } : {credentials:'same-origin', cache:'no-store'});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Workbench unavailable');
      draw(data); status.textContent = '';
    } catch (error) { status.textContent = error.message; }
    finally { busy = false; }
  }
  disclosure.addEventListener('toggle', () => {
    try { localStorage.setItem(key, String(disclosure.open)); } catch (_) {}
    if (disclosure.open) send();
  });
  root.addEventListener('click', event => {
    const button = event.target.closest('[data-awb-action]');
    if (!button) return;
    const action = button.dataset.awbAction;
    if (action === 'active') {
      if (!state?.active_path) { status.textContent = 'No active dataset.'; return; }
      send({action:'select', path:state.active_path});
    } else if (action === 'select') send({action, path:$('path').value});
    else if (action === 'checkpoint') send({action, label:$('label').value});
    else send({action});
  });
  if (disclosure.open) send();
})();
