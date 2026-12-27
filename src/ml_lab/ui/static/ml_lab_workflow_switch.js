(() => {
  'use strict';
  const dialog = document.querySelector('[data-workflow-switch-dialog]');
  const opener = document.querySelector('[data-workflow-switch-open]');
  if (!dialog || !opener) return;
  const cancel = dialog.querySelector('[data-workflow-switch-cancel]');
  const form = dialog.querySelector('form');
  opener.addEventListener('click', () => dialog.showModal());
  cancel?.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => opener.focus());
  form?.addEventListener('submit', () => {
    const submit = form.querySelector('[type="submit"]');
    if (submit) {
      submit.disabled = true;
      submit.textContent = 'Starting new workflow…';
    }
  });
})();
