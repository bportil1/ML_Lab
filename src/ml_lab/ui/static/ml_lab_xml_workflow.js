/* WCS-02: progressive enhancement of existing XML collection forms.
 * The server remains authoritative. Never automatically replay a POST or write.
 * Scope draft storage to one browser tab, registered instance and mount.
 */
(() => {
  'use strict';
  const main = document.getElementById('mlwb-main');
  const initial = main?.querySelector('[data-xml-workflow]');
  if (!initial || !window.fetch || !window.history?.pushState) return;
  const instance = initial.dataset.instance;
  const scope = document.body.dataset.workspaceScope;
  const routes = JSON.parse(initial.dataset.routes).map(x => new URL(x, location.href));
  const key = `mlwb.xml.draft.v1:${scope}:${instance}:${routes[0].pathname}`;
  const namespace = `${instance}:${routes[0].pathname}`;
  const allowed = url => url.origin === location.origin && routes.some(r => r.pathname === url.pathname);
  const stage = () => main.querySelector('[data-xml-workflow]')?.dataset.stage;
  let sequence = 0, current = 0, busy = false, pendingWrite = false, epoch = 0;
  let viewerRequested = false;
  const views = new Map();
  let currentUrl = location.href;
  let order = [0];
  const marker = () => main.querySelector('[data-xml-workflow]');
  const status = document.createElement('div');
  status.className = 'mlwb-xml-operation-status';
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  status.hidden = true;
  function message(text, error = false) {
    if (!status.isConnected) main.prepend(status);
    status.className = error ? 'alert data-alert mlwb-xml-operation-status' : 'tip mlwb-xml-operation-status';
    status.textContent = text;
    status.hidden = !text;
    status.setAttribute('role', error ? 'alert' : 'status');
  }
  function notify() {
    document.dispatchEvent(new Event('mlwb:xml-view'));
    if (!viewerRequested && main.querySelector('[data-xml-group-union]')) {
      viewerRequested = true;
      const url = new URL(marker().dataset.viewerUrl, location.href);
      if (url.origin === location.origin) {
        // Inventory loads this script natively on a full-page visit. Reuse it
        // if present; otherwise mount the known local asset, not response scripts.
        if (!Array.from(document.scripts).some(s => s.src === url.href)) {
          const script = document.createElement('script');
          script.src = url.href;
          script.onerror = () => { viewerRequested = false; message('XML graph viewer could not load; the collection tables remain available.', true); };
          document.head.append(script);
        }
      }
    }
  }
  function formData(form, submitter) {
    const data = new FormData(form);
    if (submitter?.name && !submitter.disabled) data.append(submitter.name, submitter.value);
    return data;
  }
  function readDraft() {
    try { return JSON.parse(sessionStorage.getItem(key) || 'null'); } catch (_) { return null; }
  }
  function saveDraft() {
    const forms = main.querySelectorAll('form[data-xml-workflow-draft]');
    const form = forms[forms.length - 1];
    if (!form || busy) return;
    const url = new URL(form.action, location.href);
    if (!allowed(url)) return;
    const data = new URLSearchParams(formData(form));
    // Drafts never contain write authorization or a stale C4 preview payload.
    data.delete('confirm'); data.delete('overwrite'); data.delete('action');
    if (url.pathname === routes[1].pathname) {
      if (!data.get('directory')) return;
    } else if (url.pathname === routes[2].pathname) {
      if (!data.get('directory')) return;
      data.set('mode', data.has('selected') ? 'review' : 'inspect');
    } else if (url.pathname === routes[3].pathname) {
      data.delete('recipe_json'); data.delete('auto_all');
      data.set('mode', data.has('field') ? 'validate' : data.get('record_root') ? 'fields' : 'inspect');
    } else if (url.pathname === routes[4].pathname) {
      if (!data.get('recipe_json')) return;
      data.set('mode', 'preview');
    } else return; // Provenance operations are intentionally not replayed.
    try { sessionStorage.setItem(key, JSON.stringify({url: url.href, fields: data.toString()})); }
    catch (_) { /* Browser storage is optional, not a processing limit. */ }
  }
  function rememberView() {
    const active = document.activeElement;
    const focusId = main.contains(active) ? active.id : '';
    views.set(current, {nodes: Array.from(main.childNodes).filter(n => n !== status),
      title: document.title, url: currentUrl, x: window.scrollX, y: window.scrollY, focusId});
  }
  function restoreView(entry) {
    main.replaceChildren(...entry.nodes);
    // Restoring a historical view must not carry prior write permission.
    main.querySelectorAll('input[type="checkbox"][name="confirm"], input[type="checkbox"][name="overwrite"]').forEach(input => { input.checked = false; });
    document.title = entry.title;
    message('Previous workflow view restored. Run the relevant validation or preview again to refresh its evidence.');
    notify();
    document.getElementById(entry.focusId)?.focus({preventScroll: true});
    window.scrollTo(entry.x, entry.y);
  }
  history.scrollRestoration = 'manual';
  history.replaceState({...history.state, mlXml: namespace, view: current}, '', location.href);
  window.addEventListener('popstate', event => {
    if (event.state?.mlXml !== namespace || !views.has(event.state.view)) {
      // Never reload or replay a POST; only a normal GET can rebuild an absent view.
      location.replace(location.href); return;
    }
    saveDraft(); rememberView(); epoch++;
    current = event.state.view;
    currentUrl = location.href;
    restoreView(views.get(current));
    if (busy) message('An earlier operation is still running. Its response will not replace this view.');
  });
  async function operate(url, method, data, submitter = null, resume = false) {
    if (busy) { message('An XML operation is already running.'); return; }
    const write = method === 'POST' && (url.pathname === routes[3].pathname && data.get('mode') === 'save' ||
      url.pathname === routes[4].pathname && ['export','export_replace'].includes(data.get('mode')) ||
      url.pathname === routes[5].pathname && ['resume','regenerate','resume_explicit','regenerate_explicit'].includes(data.get('action')));
    const startEpoch = epoch;
    saveDraft(); busy = true; pendingWrite = write;
    const oldScroll = [window.scrollX, window.scrollY];
    const sameStage = url.pathname === location.pathname;
    main.setAttribute('aria-busy', 'true');
    message(write ? 'Writing project artifact. Do not submit again while this operation runs.' : 'Working on the XML collection…');
    // Prevent edits to the submitted snapshot until the server has responded.
    const locked = Array.from(main.children).filter(n => n !== status && !n.inert);
    locked.forEach(n => { n.inert = true; });
    const unlock = () => locked.forEach(n => { n.inert = false; });
    try {
      const response = await fetch(url.href, {method, body: method === 'POST' ? new URLSearchParams(data) : undefined,
        credentials:'same-origin', redirect:'error', cache:'no-store', headers:{Accept:'text/html, application/json'}});
      if (startEpoch !== epoch) return;
      const actual = new URL(response.url || url.href, location.href);
      if (!allowed(actual)) throw new Error('Unexpected response destination.');
      const disposition = response.headers.get('Content-Disposition') || '';
      if (response.ok && /^attachment\b/i.test(disposition)) {
        const blob = await response.blob();
        if (startEpoch !== epoch) return;
        const href = URL.createObjectURL(blob), a = document.createElement('a');
        a.href = href; a.download = url.pathname === routes[3].pathname ? 'xml_collection_recipe.json' : 'xml_collection_review.json';
        document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(href), 0);
        message('JSON download prepared; your workflow remains open.'); return;
      }
      if (!(response.headers.get('Content-Type') || '').includes('text/html')) throw new Error(`Unexpected response (HTTP ${response.status}).`);
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      if (startEpoch !== epoch) return;
      const next = doc.getElementById('mlwb-main'), nextMarker = next?.querySelector('[data-xml-workflow]');
      if (!nextMarker || nextMarker.dataset.instance !== instance || doc.body.dataset.workspaceScope !== scope)
        throw new Error(`XML response unavailable (HTTP ${response.status}).`);
      const alert = next.querySelector('.data-alert');
      if (!response.ok || alert) throw new Error(alert?.textContent.trim() || `HTTP ${response.status}`);
      // Do not execute arbitrary scripts from fetched documents. All route
      // operations and controls remain server-rendered with normal escaping.
      next.querySelectorAll('script').forEach(script => script.remove());
      unlock();
      rememberView();
      const abandoned = order.splice(order.indexOf(current) + 1);
      abandoned.forEach(id => views.delete(id));
      current = ++sequence;
      order.push(current);
      currentUrl = actual.href;
      main.replaceChildren(...Array.from(next.childNodes));
      document.title = doc.title;
      history.pushState({mlXml: namespace, view: current}, '', actual.href);
      notify();
      if (sameStage) {
        // Retain the destination/focus of the action when it still exists.
        const replacement = submitter && Array.from(main.querySelectorAll('button')).find(b =>
          b.name === submitter.name && b.value === submitter.value && b.textContent.trim() === submitter.textContent.trim());
        replacement?.focus({preventScroll:true}); window.scrollTo(...oldScroll);
      } else { main.focus({preventScroll:true}); window.scrollTo(0, 0); }
      message(resume ? 'Draft reopened and rechecked. No export was replayed.' : 'Operation complete.');
    } catch (error) {
      if (startEpoch === epoch) message(`${error.message} ${write ? 'Check the destination and publication before retrying; the write may already have completed.' : 'Your current inputs have been kept.'}`, true);
    } finally {
      unlock();
      busy = false; pendingWrite = false; main.removeAttribute('aria-busy'); saveDraft();
      if (startEpoch !== epoch) {
        message('Earlier operation finished while you were on another view. Verify its output before retrying.');
        notify();
      }
    }
  }
  main.addEventListener('submit', event => {
    const form = event.target, submitter = event.submitter;
    const url = new URL(submitter?.getAttribute('formaction') || form.action, location.href);
    const method = (submitter?.getAttribute('formmethod') || form.method).toUpperCase();
    if (!allowed(url) || method !== 'POST' || form.target && form.target !== '_self') return;
    event.preventDefault();
    if (submitter?.matches('[data-xml-validated-preview]') && submitter.disabled) return;
    operate(url, method, formData(form, submitter), submitter);
  });
  main.addEventListener('input', event => {
    const form = event.target.form;
    if (stage() !== 'xml_collection_recipe' || !form?.matches('[data-xml-workflow-draft]') || !event.target.name) return;
    const preview = form.querySelector('[data-xml-validated-preview]');
    if (preview) { preview.disabled = true; form.querySelector('[data-xml-recipe-dirty]').hidden = false; }
  });
  document.addEventListener('click', event => {
    const a = event.target.closest('a[href]');
    if (!a || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || a.download || a.target && a.target !== '_self') return;
    const url = new URL(a.href, location.href);
    if (!allowed(url) || url.hash) return;
    event.preventDefault();
    if (busy) { message('An XML operation is already running.'); return; }
    // Existing back links restore the previous interactive view instead of an
    // empty GET form, but do not re-run any scientific operation or export.
    const position = order.indexOf(current);
    let prior = position - 1;
    while (prior >= 0 && (!views.has(order[prior]) || new URL(views.get(order[prior]).url).pathname !== url.pathname)) prior--;
    if (a.classList.contains('back') && prior >= 0) {
      history.go(prior - position); return;
    }
    operate(url, 'GET', new URLSearchParams());
  });
  window.addEventListener('pagehide', saveDraft);
  window.addEventListener('beforeunload', event => {
    if (pendingWrite) { event.preventDefault(); event.returnValue = ''; }
  });
  const draft = readDraft();
  if (draft?.url && typeof draft.fields === 'string' && !main.querySelector('form[data-xml-workflow-draft] input[name="selected"]')) {
    let url;
    try { url = new URL(draft.url, location.href); } catch (_) { return; }
    if (allowed(url) && [1,2,3,4].some(i => routes[i].pathname === url.pathname)) {
      const resume = document.createElement('button');
      resume.type = 'button'; resume.className = 'button secondary'; resume.textContent = 'Resume XML collection draft (revalidate)';
      resume.addEventListener('click', () => {
        const data = new URLSearchParams(draft.fields);
        data.delete('confirm'); data.delete('overwrite'); data.delete('action');
        if (url.pathname === routes[4].pathname) data.set('mode','preview');
        else if (url.pathname === routes[3].pathname) data.set('mode', data.has('field') ? 'validate' : data.get('record_root') ? 'fields' : 'inspect');
        else if (url.pathname === routes[2].pathname) data.set('mode',data.has('selected') ? 'review' : 'inspect');
        operate(url,'POST',data,null,true);
      });
      initial.append(resume);
    }
  }
})();
