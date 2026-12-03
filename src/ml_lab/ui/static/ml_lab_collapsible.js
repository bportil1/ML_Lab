/* WCS-05: presentation-only disclosures. Never submit a form, replace a
 * scientific node, change a source selection, or alter controller-owned hidden
 * attributes. WCS-02 can detach/reinsert the same nodes safely. */
(() => {
  'use strict';
  const scope = document.body.dataset.workspaceScope;
  const instance = document.body.dataset.mlwbFoldInstance;
  const mount = document.body.dataset.mlwbFoldMount;
  const prefix = scope && instance && mount ?
    `mlwb.fold.v1:${JSON.stringify([scope, instance, mount])}:` : null;
  const memory = new Map();
  const panels = new WeakMap(), navs = new WeakMap(), disclosures = new WeakSet();
  const panelSelector = '[data-mlwb-fold]';
  const noticeSelector = '[role="alert"], [role="status"], [aria-live]:not([aria-live="off"]), .alert, .data-alert, [data-mlwb-fold-status]';
  function read(key) {
    if (memory.has(key)) return memory.get(key);
    try {
      const raw = prefix && sessionStorage.getItem(prefix + key);
      if (raw === 'closed' || raw === 'open') return raw;
    } catch (_) { /* Private browsing/storage quotas are not workflow blockers. */ }
    return null;
  }
  function write(key, state) {
    memory.set(key, state);
    try { if (prefix) sessionStorage.setItem(prefix + key, state); } catch (_) { /* optional */ }
  }
  function makeButton(label) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'mlwb-fold-toggle';
    button.setAttribute('aria-label', label);
    const arrow = document.createElement('span');
    arrow.className = 'mlwb-fold-chevron';
    arrow.setAttribute('aria-hidden', 'true');
    button.append(arrow);
    return button;
  }
  function updateButton(button, open, label) {
    button.setAttribute('aria-expanded', String(open));
    button.setAttribute('aria-label', `${open ? 'Collapse' : 'Expand'} ${label}`);
    button.title = `${open ? 'Collapse' : 'Expand'} ${label}`;
  }
  function noticeText(panel) {
    const texts = new Set();
    for (const el of panel.querySelectorAll(noticeSelector)) {
      if (el.closest('[data-mlwb-fold-notices]') || el.closest('[hidden], .hidden, [aria-hidden="true"]')) continue;
      // Avoid repeated text from a status container and its child.
      const text = el.textContent.trim();
      if (text) texts.add(text);
    }
    return [...texts];
  }
  function updateNotices(panel, record) {
    const text = noticeText(panel).join('\n');
    if (record.notices.textContent !== text) record.notices.textContent = text;
    record.notices.hidden = !text;
  }
  function setPanel(panel, open, persist = false) {
    const r = panels.get(panel);
    if (!r) return;
    if (!open && panel.contains(document.activeElement) && !r.header.contains(document.activeElement)) r.button.focus({preventScroll:true});
    panel.toggleAttribute('data-mlwb-folded', !open);
    updateButton(r.button, open, r.label);
    r.observer?.disconnect();
    if (open) r.notices.hidden = true;
    else {
      updateNotices(panel, r);
      // Observe only collapsed panels, coalesce result/status updates, and
      // ignore our own mirrors. No analysis or layout polling is performed.
      r.observer?.observe(panel, {subtree:true, childList:true, characterData:true,
        attributes:true, attributeFilter:['hidden','class','aria-hidden','role','aria-live']});
    }
    if (persist) write('panel:' + panel.dataset.mlwbFold, open ? 'open' : 'closed');
  }
  function initPanel(panel) {
    let r = panels.get(panel);
    if (!r) {
      let heading = panel.querySelector(':scope > h2, :scope > h3, :scope > h4, :scope > .section-head h2, :scope > .section-head h3, :scope > .card-head h2, :scope > .card-head h3, :scope > .mlwb-hia-heading h3');
      if (!heading || heading.matches('[role=status], [role=alert], [aria-live]')) {
        heading = document.createElement('h2');
        heading.textContent = panel.dataset.mlwbFoldLabel || panel.getAttribute('aria-label') || 'Section details';
        panel.prepend(heading);
      }
      const label = heading.textContent.trim();
      let header = heading;
      while (header.parentElement !== panel) header = header.parentElement;
      header.setAttribute('data-mlwb-fold-head', '');
      const button = makeButton(label);
      heading.classList.add('mlwb-fold-heading');
      heading.prepend(button);
      const notices = document.createElement('div');
      notices.className = 'mlwb-fold-notices';
      notices.setAttribute('data-mlwb-fold-notices','');
      notices.setAttribute('role','status');
      notices.hidden = true;
      header.after(notices);
      r = {label, header, button, notices, queued:false};
      if (typeof MutationObserver !== 'undefined') r.observer = new MutationObserver(changes => {
        if (r.queued || !changes.some(c => {
          const target = c.target.nodeType === 1 ? c.target : c.target.parentElement;
          return target && !target.closest('[data-mlwb-fold-notices]');
        })) return;
        r.queued = true;
        requestAnimationFrame(() => {
          r.queued = false;
          if (panel.isConnected && panel.hasAttribute('data-mlwb-folded')) updateNotices(panel, r);
        });
      });
      panels.set(panel, r);
      button.addEventListener('click', () => setPanel(panel, panel.hasAttribute('data-mlwb-folded'), true));
    }
    const saved = read('panel:' + panel.dataset.mlwbFold);
    setPanel(panel, saved ? saved === 'open' : !panel.hasAttribute('data-mlwb-folded'));
  }
  function setNav(nav, open, persist = false) {
    const r = navs.get(nav);
    nav.toggleAttribute('data-mlwb-nav-folded', !open);
    updateButton(r.button, open, r.label);
    if (persist) write('nav:' + nav.dataset.mlwbFoldNav, open ? 'open' : 'closed');
  }
  function initNav(nav) {
    if (!navs.has(nav)) {
      const previous = nav.previousElementSibling;
      let header = previous?.matches('.mlwb-sidebar-title, .mlwb-subtitle') ? previous : null;
      const label = nav.getAttribute('aria-label') || 'Navigation';
      const button = makeButton(label);
      if (!header) {
        header = document.createElement('div');
        header.className = 'mlwb-fold-nav-heading';
        header.textContent = label;
        nav.before(header);
      }
      header.classList.add('mlwb-fold-heading');
      header.prepend(button);
      navs.set(nav, {button,label});
      button.addEventListener('click', () => setNav(nav, nav.hasAttribute('data-mlwb-nav-folded'), true));
    }
    setNav(nav, read('nav:' + nav.dataset.mlwbFoldNav) !== 'closed');
  }
  function initDisclosure(details) {
    const key = 'details:' + details.dataset.mlwbDisclosure;
    const saved = read(key);
    if (saved) details.open = saved === 'open';
    if (disclosures.has(details)) return;
    disclosures.add(details);
    const summary = details.querySelector(':scope > summary');
    // Store only intentional user activation, not programmatic state changes.
    summary?.addEventListener('click', event => {
      if (event.defaultPrevented || event.target.closest('a,button,input,select,textarea')) return;
      write(key, details.open ? 'closed' : 'open');
    });
  }
  function reveal(element) {
    for (let node = element; node; node = node.parentElement) {
      if (panels.has(node) && node.hasAttribute('data-mlwb-folded')) setPanel(node, true);
      if (node.tagName === 'DETAILS') node.open = true;
      if (navs.has(node) && node.hasAttribute('data-mlwb-nav-folded')) setNav(node, true);
    }
  }
  function revealAnchor() {
    if (!location.hash) return;
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (target) reveal(target);
  }
  function refresh() {
    document.querySelectorAll(panelSelector).forEach(initPanel);
    document.querySelectorAll('[data-mlwb-fold-nav]').forEach(initNav);
    document.querySelectorAll('details[data-mlwb-disclosure]').forEach(initDisclosure);
    revealAnchor();
  }
  // A required input inside a collapsed section still participates in the
  // original form. Reveal it before native validation tries to focus it.
  document.addEventListener('invalid', event => reveal(event.target), true);
  window.addEventListener('hashchange', revealAnchor);
  window.addEventListener('pageshow', refresh);
  document.addEventListener('mlwb:xml-view', refresh);
  // WCS-02 emits the event synchronously after a workspace replacement. No
  // extra HTTP requests, script loading or synthetic input events are needed.
  refresh();
})();
