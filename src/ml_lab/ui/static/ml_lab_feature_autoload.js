/* Load the active profile without blocking navigation or submitting a form. */
(() => {
  'use strict';
  const holder = document.querySelector('[data-feature-autoload]');
  if (!holder) return;
  const status = holder.querySelector('[data-feature-load-status]');
  let pending = false;
  async function load() {
    if (pending) return;
    pending = true;
    status.textContent = 'Loading the active dataset profile…';
    holder.setAttribute('aria-busy', 'true');
    const finishFeedback = window.MLLabFeedback?.begin(holder, 'Loading active profile…');
    try {
      const response = await fetch(holder.dataset.url, {
        credentials: 'same-origin', cache: 'no-store', headers: {Accept: 'text/html'}
      });
      if (!response.ok) throw new Error('Profile unavailable');
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      const incoming = doc.querySelector('[data-feature-workbench]');
      const main = document.querySelector('#mlwb-main');
      const replacement = doc.querySelector('#mlwb-main');
      if (!incoming || !main || !replacement) throw new Error('Profile unavailable');
      // Replace only the content of this page. The server verifies the pinned
      // source and generation before producing the profile.
      main.replaceChildren(...Array.from(replacement.childNodes, node => document.importNode(node, true)));
      const scriptURL = Array.from(doc.scripts).find(script =>
        script.src && new URL(script.src, location.href).pathname.endsWith('/ml_lab_feature_profiling.js'));
      if (scriptURL) {
        const script = document.createElement('script');
        script.src = scriptURL.src;
        document.body.appendChild(script);
      }
    } catch (_error) {
      status.textContent = 'The profile could not be loaded. Your dataset selection was retained.';
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.className = 'button secondary';
      retry.textContent = 'Retry profile';
      retry.addEventListener('click', () => { retry.remove(); load(); });
      holder.appendChild(retry);
    } finally {
      pending = false;
      finishFeedback?.();
      holder.removeAttribute('aria-busy');
    }
  }
  load();
})();
