/* WCS-06: contextual, read-only inspections. The profile table and matrix stay
 * mounted; a failed or stale request never replaces existing scientific data. */
(() => {
  'use strict';
  const root = document.querySelector('[data-feature-workbench]');
  if (!root) return;
  const status = root.querySelector('[data-feature-status]');
  const selected = () => ({selected: root.dataset.selected || null,
    left: root.dataset.left || null, right: root.dataset.right || null});
  const pinned = () => ({instance_id: root.dataset.instanceId, generation: root.dataset.generation,
    revision: root.dataset.revision, source_sha256: root.dataset.sourceSha256,
    profile_key: root.dataset.profileKey});
  let latest = 0;
  let pending;
  const filter = root.querySelector('[data-feature-filter]');
  if (filter) {
    filter.hidden = false;
    const inputs = [...filter.querySelectorAll('[data-feature-filter-name]')];
    const rows = [...root.querySelectorAll('[data-matrix-row]')];
    const cells = [...root.querySelectorAll('[data-matrix-column]')];
    const count = root.querySelector('[data-matrix-count]');
    function apply() {
      const names = new Set(inputs.filter(input => input.checked).map(input => input.value));
      rows.forEach(row => { row.hidden = !names.has(row.dataset.matrixRow); });
      cells.forEach(cell => { cell.hidden = !names.has(cell.dataset.matrixColumn); });
      count.textContent = String(names.size);
    }
    filter.addEventListener('change', e => { if (e.target.matches('[data-feature-filter-name]')) apply(); });
    filter.querySelector('[data-feature-filter-search]').addEventListener('input', e => {
      const query = e.target.value.toLocaleLowerCase();
      inputs.forEach(input => { input.closest('label').hidden = !input.value.toLocaleLowerCase().includes(query); });
    });
    filter.querySelector('[data-feature-filter-all]').addEventListener('click', () => {
      inputs.forEach(input => { input.checked = true; }); apply();
    });
    filter.querySelector('[data-feature-filter-none]').addEventListener('click', () => {
      inputs.forEach(input => { input.checked = false; }); apply();
    });
  }
  function updateSelection(fragment) {
    for (const key of ['selected', 'left', 'right']) root.dataset[key] = fragment.dataset[key] || '';
    for (const link of root.querySelectorAll('[data-feature-select]')) {
      if (link.dataset.featureSelect === root.dataset.selected) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    for (const link of root.querySelectorAll('[data-feature-left]')) {
      const match = (link.dataset.featureLeft === root.dataset.left && link.dataset.featureRight === root.dataset.right)
        || (link.dataset.featureLeft === root.dataset.right && link.dataset.featureRight === root.dataset.left);
      if (match) link.setAttribute('aria-current', 'true'); else link.removeAttribute('aria-current');
    }
    // Preserve the inspected feature/pair if the user changes the metric.
    root.querySelectorAll('form.mlwb-feature-picker input[type=hidden]').forEach(input => {
      if (['selected', 'left', 'right'].includes(input.name)) input.value = root.dataset[input.name];
    });
    const exportLink = document.querySelector('[data-feature-export]');
    if (exportLink) {
      const url = new URL(exportLink.href, document.baseURI);
      for (const [key, value] of Object.entries(selected())) {
        if (value === null) url.searchParams.delete(key); else url.searchParams.set(key, value);
      }
      url.searchParams.set('metric', root.dataset.metric);
      exportLink.href = url.href;
    }
  }
  root.addEventListener('click', async event => {
    const link = event.target.closest('a[data-feature-select], a[data-feature-left]');
    if (!link || event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const feature = link.hasAttribute('data-feature-select');
    const choices = selected();
    if (feature) choices.selected = link.dataset.featureSelect;
    else { choices.left = link.dataset.featureLeft; choices.right = link.dataset.featureRight; }
    const serial = ++latest;
    const metricInput = root.querySelector('#matrix-metric');
    if (metricInput) metricInput.value = root.dataset.metric;
    pending?.abort(); pending = new AbortController();
    status.textContent = 'Inspecting verified observations…';
    root.setAttribute('aria-busy', 'true');
    try {
      const response = await fetch(root.dataset.inspectUrl, {
        method: 'POST', credentials: 'same-origin', signal: pending.signal,
        headers: {'Content-Type': 'application/json', 'Accept': 'text/html, application/json'},
        body: JSON.stringify({...choices, ...pinned()})
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || `Inspection failed (HTTP ${response.status})`);
      }
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      const fragment = doc.querySelector('[data-feature-fragment]');
      if (serial !== latest) return;
      const kind = feature ? 'feature' : 'pair';
      // Update only the requested inspector. The other panel, its table state,
      // the full matrix and its filters are not replaced.
      const incoming = fragment?.querySelector(`[data-feature-detail="${kind}"]`);
      const existing = root.querySelector(`[data-feature-detail="${kind}"]`);
      if (!incoming || !existing) throw new Error('Unexpected inspection response; reopen Feature Profiling');
      const panel = existing.closest('section');
      existing.replaceWith(document.importNode(incoming, true));
      updateSelection(fragment);
      if (panel?.hasAttribute('data-mlwb-folded')) panel.querySelector('.mlwb-fold-toggle')?.click();
      // The existing table controller observes inserted detail tables. No
      // XML-workspace event or sidebar revalidation is needed here.
      status.textContent = feature ? 'Feature inspection updated.' : 'Relationship inspection updated.';
      panel?.scrollIntoView({block: 'nearest'});
    } catch (error) {
      if (serial === latest && error.name !== 'AbortError') status.textContent = error.message;
    } finally {
      if (serial === latest) root.removeAttribute('aria-busy');
    }
  });
  const metricForm = root.querySelector('[data-feature-metric-form]');
  metricForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const metricInput = metricForm.querySelector('#matrix-metric');
    const metric = metricInput.value;
    const serial = ++latest;
    pending?.abort(); pending = new AbortController();
    status.textContent = 'Updating relationship metric…';
    root.setAttribute('aria-busy', 'true');
    try {
      const response = await fetch(root.dataset.inspectUrl, {method: 'POST', credentials: 'same-origin',
        signal: pending.signal, headers: {'Content-Type': 'application/json', 'Accept': 'application/json'},
        body: JSON.stringify({...selected(), ...pinned(), view: 'matrix', metric})});
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || `Matrix update failed (HTTP ${response.status})`);
      }
      const matrix = await response.json();
      if (serial !== latest) return;
      const rows = [...root.querySelectorAll('[data-matrix-row]')];
      const columns = rows.map(row => [...row.querySelectorAll('[data-matrix-column]')]);
      // Verify the entire returned axis and cell identity before touching any
      // data. A changed source must never partially overwrite this matrix.
      if (matrix.metric !== metric || !Array.isArray(matrix.rows) || matrix.rows.length !== rows.length ||
          matrix.rows.some((row,i) => row.name !== rows[i].dataset.matrixRow ||
            !Array.isArray(row.cells) || row.cells.length !== columns[i].length ||
            row.cells.some((cell,j) => cell.other !== columns[i][j].dataset.matrixColumn))) {
        throw new Error('Matrix axes changed; reopen Feature Profiling');
      }
      rows.forEach((row,i) => {
        columns[i].forEach((td,j) => {
          const cell = matrix.rows[i].cells[j];
          td.dataset.strength = String(cell.strength);
          td.dataset.matrixPalette = cell.sign === 'negative' ? 'blue' : 'teal';
          td.dataset.matrixState = cell.value === null ? 'unavailable' : 'measured';
          td.classList.toggle('mlwb-dep-negative', cell.sign === 'negative');
          td.classList.toggle('mlwb-dep-positive', cell.sign !== 'negative');
          const anchor = td.querySelector('a');
          if (!anchor) return;
          const format = (value, n) => value === null ? '—' : Number(Number(value).toPrecision(n)).toString();
          anchor.textContent = format(cell.value,3);
          anchor.title = `${matrix.rows[i].name} versus ${cell.other} · ${cell.pair_count ?? 'Unknown'} paired rows · ${matrix.metric_label} ${cell.value === null ? 'Not estimated' : format(cell.value,5)}`;
          const url = new URL(anchor.href, document.baseURI);
          url.searchParams.set('metric', metric);
          anchor.href = url.href;
        });
      });
      root.dataset.metric = metric;
      root.querySelectorAll('[data-feature-select]').forEach(anchor => {
        const url = new URL(anchor.href, document.baseURI);
        url.searchParams.set('metric', metric); anchor.href = url.href;
      });
      // Reuse the existing selection update without replacing either inspector.
      updateSelection({dataset: root.dataset});
      metricInput.value = metric;
      status.textContent = 'Relationship metric updated.';
    } catch (error) {
      if (serial === latest && error.name !== 'AbortError') {
        metricInput.value = root.dataset.metric;
        status.textContent = error.message;
      }
    } finally {
      if (serial === latest) root.removeAttribute('aria-busy');
    }
  });
  const exportLink = document.querySelector('[data-feature-export]');
  exportLink?.addEventListener('click', async event => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const url = new URL(exportLink.href, document.baseURI);
    url.search = ''; url.hash = '';
    status.textContent = 'Preparing complete profile export…';
    try {
      const response = await fetch(url, {method: 'POST', credentials: 'same-origin',
        headers: {'Content-Type': 'application/json', 'Accept': 'application/json'},
        body: JSON.stringify({...selected(), ...pinned(), metric: root.dataset.metric})});
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || `Profile export failed (HTTP ${response.status})`);
      }
      const objectUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement('a'); link.href = objectUrl;
      link.download = 'ml-lab-feature-profile.json'; document.body.append(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      status.textContent = 'Complete profile download requested.';
    } catch (error) { status.textContent = error.message; }
  });
})();
