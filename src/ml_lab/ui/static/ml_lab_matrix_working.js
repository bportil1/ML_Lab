/** ML_Lab owner IO only; all layout/editing is provided by PAH_Shared. */
(() => {
  const root = document.getElementById('matrix-working');
  if (!root) return;
  const fetchJson = async (url, body) => {
    const options = {cache:'no-store', headers:{Accept:'application/json'}};
    if (body !== undefined) {
      options.method = 'POST'; options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    const response = await fetch(url, options);
    const payload = await response.json();
    if (!response.ok) throw Error(payload.error || `Request failed (${response.status})`);
    return payload;
  };
  Promise.all([import(root.dataset.sharedWorkbenchUrl), fetchJson(root.dataset.workbenchUrl)])
    .then(([shared, initial]) => shared.mountMatrixWorkbench(root, {
      source:initial.source, initialPreview:initial,
      preview:request=>fetchJson(root.dataset.workbenchUrl, request),
      finalize:request=>fetchJson(root.dataset.finalizeUrl, request),
      allowDuration:false,
    })).catch(error=>{ root.textContent = `Shared working matrix unavailable: ${error.message}`; });
})();
