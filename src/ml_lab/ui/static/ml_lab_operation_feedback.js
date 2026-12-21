/* Local feedback for explicit operations. Never disable navigation globally. */
(() => {
  'use strict';
  const active = new WeakMap();
  const submitted = new Set();
  function begin(target, message = 'Working…') {
    if (!target) return () => {};
    let state = active.get(target);
    if (!state) {
      const notice = document.createElement('div');
      notice.className = 'mlwb-operation-status';
      notice.setAttribute('role', 'status');
      const spinner = document.createElement('span');
      spinner.className = 'mlwb-operation-spinner';
      spinner.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      notice.append(spinner, label);
      target.insertAdjacentElement('beforebegin', notice);
      state = {notice, label, count: 0, inert: target.inert,
        busy: target.getAttribute('aria-busy')};
      active.set(target, state);
      target.inert = true;
      target.classList.add('mlwb-operation-busy');
      target.setAttribute('aria-busy', 'true');
    }
    state.count++;
    state.notice.dataset.state = 'busy';
    state.notice.setAttribute('role', 'status');
    state.label.textContent = message;
    let finished = false;
    return error => {
      if (finished) return;
      finished = true;
      if (--state.count) return;
      target.inert = state.inert;
      target.classList.remove('mlwb-operation-busy');
      if (state.busy === null) target.removeAttribute('aria-busy');
      else target.setAttribute('aria-busy', state.busy);
      active.delete(target);
      if (error) {
        state.notice.dataset.state = 'error';
        state.notice.setAttribute('role', 'alert');
        state.label.textContent = String(error.message || error);
      } else state.notice.remove();
    };
  }
  window.MLLabFeedback = {begin};
  document.addEventListener('submit', event => {
    const form = event.target;
    if (!(form instanceof HTMLFormElement) || event.defaultPrevented ||
        !form.closest('#mlwb-main') || form.method === 'dialog' ||
        event.submitter?.hasAttribute('data-no-operation-feedback') ||
        event.submitter?.name === 'download' || form.target === '_blank') return;
    if (submitted.has(form)) { event.preventDefault(); return; }
    submitted.add(form);
    // Allow native form serialization, including the clicked action button.
    setTimeout(() => {
      if (event.defaultPrevented) { submitted.delete(form); return; }
      const finish = begin(form, 'Submitting request…');
      form._mlwbFinishFeedback = finish;
    }, 0);
  });
  window.addEventListener('pageshow', () => {
    submitted.forEach(form => form._mlwbFinishFeedback?.());
    submitted.clear();
  });
})();
