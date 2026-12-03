/* WCS-03: operate on the complete field catalog, not just visible table rows.
 * Delegation also covers the in-place XML workspace and restored history views.
 */
(() => {
  'use strict';
  const inputs = table => Array.from(table.querySelectorAll('input[data-predictor]'));
  const tableFor = controls => controls.closest('form')?.querySelector('[data-predictor-table]');
  function render(controls) {
    const table = tableFor(controls);
    if (!table) return;
    const fields = inputs(table);
    const count = controls.querySelector('[data-predictor-count]');
    if (count) count.textContent = `${fields.filter(field => field.checked).length} selected / ${fields.length} fields`;
  }
  const refresh = () => document.querySelectorAll('[data-predictor-controls]').forEach(render);
  document.addEventListener('click', event => {
    const button = event.target.closest('[data-predictor-action]');
    if (!button) return;
    const controls = button.closest('[data-predictor-controls]');
    const table = tableFor(controls);
    if (!table) return;
    const action = button.dataset.predictorAction;
    if (!['all', 'clear'].includes(action)) return;
    const targets = new Set(Array.from(table.querySelectorAll('input[name="targets"]:checked'), item => item.value));
    let changed = null;
    for (const field of inputs(table)) {
      if (field.disabled) continue;
      // Preserve explicitly selected metadata, but never select it in bulk.
      // Do not turn a selected target into a predictor.
      const next = action === 'clear' ? false : targets.has(field.value) ? false :
        field.hasAttribute('data-predictor-metadata') ? field.checked : true;
      if (field.checked !== next) { field.checked = next; changed = field; }
    }
    // Notify WCS-02 once, after the whole atomic selection update. Dispatching
    // one event per row would repeatedly scan large tables and dirty the recipe.
    if (changed) changed.dispatchEvent(new Event('input', {bubbles: true}));
    render(controls);
  });
  document.addEventListener('change', event => {
    const table = event.target.closest('[data-predictor-table]');
    if (!table || !event.target.matches('input[data-predictor], input[name="targets"]')) return;
    // Feature/target roles remain mutually exclusive on both dataset forms.
    if (event.target.checked) {
      const other = event.target.name === 'targets' ? 'features' : event.target.name === 'features' ? 'targets' : null;
      if (other) for (const field of table.querySelectorAll(`input[name="${other}"]`)) {
        if (field.value === event.target.value) field.checked = false;
      }
    }
    table.closest('form')?.querySelectorAll('[data-predictor-controls]').forEach(render);
  });
  document.addEventListener('mlwb:xml-view', refresh);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', refresh);
  else refresh();
})();
