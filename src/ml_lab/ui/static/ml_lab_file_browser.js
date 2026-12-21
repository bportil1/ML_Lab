/* Project-local file chooser. Server paths remain subject to route validation. */
(() => {
  'use strict';
  const endpoint = document.body.dataset.projectBrowserUrl;
  if (!endpoint) return;
  let root = '';
  let dialog;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    return node;
  };
  function mountDialog() {
    if (dialog) return;
    dialog = element('dialog');
    dialog.className = 'mlwb-file-dialog';
    const title = element('h2', 'Browse project files');
    title.id = 'mlwb-file-dialog-title';
    dialog.setAttribute('aria-labelledby', title.id);
    const location = element('p');
    const status = element('p');
    status.setAttribute('role', 'status');
    const list = element('div');
    list.className = 'mlwb-file-list';
    const actions = element('div');
    actions.className = 'button-row';
    const up = element('button', 'Parent folder');
    const select = element('button', 'Select folder');
    const cancel = element('button', 'Cancel');
    for (const b of [up, select, cancel]) b.type = 'button';
    actions.append(up, select, cancel);
    dialog.append(title, location, status, list, actions);
    document.body.append(dialog);
    let target, current, parent, sequence = 0;
    async function navigate(directory) {
      const seq = ++sequence;
      const url = new URL(endpoint, window.location.href);
      if (directory) url.searchParams.set('directory', directory);
      url.searchParams.set('kind', target.dataset.pickerKind || target.dataset.pathKind || 'file');
      const extensions = target.dataset.pathExtensions || '';
      if (extensions) url.searchParams.set('extensions', extensions);
      status.textContent = 'Opening folder…';
      list.replaceChildren();
      select.disabled = up.disabled = true;
      try {
        const response = await fetch(url, {credentials: 'same-origin', cache: 'no-store'});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Folder unavailable');
        if (seq !== sequence || !dialog.open) return;
        root = data.root;
        current = data.directory;
        parent = data.parent;
        location.textContent = current;
        up.disabled = !parent;
        select.hidden = (target.dataset.pickerKind || target.dataset.pathKind || 'file') === 'file';
        select.disabled = false;
        status.textContent = data.entries.length ? '' : 'No matching files or folders.';
        data.entries.forEach(entry => {
          const button = element('button', (entry.kind === 'directory' ? 'Folder · ' : '') + entry.name);
          button.type = 'button';
          button.addEventListener('click', () => {
            if (entry.kind === 'directory') navigate(entry.path);
            else commit(entry.path);
          });
          list.append(button);
        });
      } catch (error) {
        if (seq === sequence) status.textContent = error.message || 'Folder unavailable';
      }
    }
    function commit(path) {
      if (target.dataset.pathMultiline === 'true') {
        target.value = target.value.trim() ? target.value.replace(/\s+$/, '') + '\n' + path : path;
      } else target.value = path;
      dialog.close();
      target.dispatchEvent(new Event('input', {bubbles: true}));
      target.dispatchEvent(new Event('change', {bubbles: true}));
    }
    up.addEventListener('click', () => { if (parent) navigate(parent); });
    select.addEventListener('click', () => { if (current) commit(current); });
    cancel.addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => { ++sequence; target?.focus(); });
    dialog.openForInput = input => {
      target = input;
      dialog.showModal();
      // Start at the project root. An absolute path can be browsed manually
      // through autocomplete when the original field permits external roots.
      navigate('');
    };
  }
  document.querySelectorAll('[data-project-file-picker]').forEach(input => {
    const button = element('button', 'Browse project…');
    button.type = 'button';
    button.className = 'button secondary mini';
    input.insertAdjacentElement('afterend', button);
    const hint = element('small', 'Browse starts at the project root. Selected paths are absolute.');
    hint.className = 'muted';
    button.insertAdjacentElement('afterend', hint);
    button.addEventListener('click', () => { mountDialog(); dialog.openForInput(input); });
  });
  document.querySelectorAll('[data-output-path-preview]').forEach(input => {
    const preview = element('small');
    preview.className = 'muted';
    preview.setAttribute('role', 'status');
    input.insertAdjacentElement('afterend', preview);
    function update() {
      const value = input.value.trim();
      if (!value) { preview.textContent = 'No output path selected.'; return; }
      if (value.startsWith('/')) { preview.textContent = 'Output: ' + value; return; }
      preview.textContent = 'Relative output path: ' + value + ' (confirm destination before saving).';
    }
    input.addEventListener('input', update);
    update();
  });
})();
