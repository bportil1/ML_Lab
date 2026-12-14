/** Owner IO only. Rendering, grouping and selection belong to PAH_Shared. */
(() => {
  const panel = document.getElementById('matrix-profile-panel');
  if (!panel) return;
  const root = document.getElementById('matrix-profile-inspector');
  const status = document.getElementById('matrix-profile-status');
  const refresh = document.getElementById('matrix-profile-refresh');
  let loaded = false, generation = 0, controller;
  async function load() {
    const current = ++generation;
    controller?.abort();
    controller = new AbortController();
    loaded = false;
    root.replaceChildren();
    status.textContent = 'Profiling the complete source…';
    refresh.disabled = true;
    try {
      const [response, shared] = await Promise.all([
        fetch(panel.dataset.profileUrl, {headers: {Accept: 'application/json'}, cache: 'no-store', signal: controller.signal}),
        import(panel.dataset.inspectorUrl),
      ]);
      const payload = await response.json();
      if (current !== generation) return;
      if (!response.ok) throw Error(payload.error || `Profile request failed (${response.status})`);
      shared.mountMatrixColumnInspector(root, payload);
      loaded = true;
      status.textContent = 'Complete source profile loaded. Refresh discards the exploratory layout.';
    } catch (error) {
      if (current !== generation) return;
      root.replaceChildren();
      status.textContent = `Column inspector unavailable: ${error.message}`;
    } finally {
      if (current === generation) refresh.disabled = false;
    }
  }
  panel.addEventListener('toggle', () => { if (panel.open && !loaded && !refresh.disabled) load(); });
  refresh.addEventListener('click', load);
  if (panel.open) load();
})();
