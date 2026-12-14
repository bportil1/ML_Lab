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
      register:root.dataset.registerUrl ? async request=>{
        const result=await fetchJson(root.dataset.registerUrl, request);
        if(result.schema!=='ml-lab.matrix-registration@1') throw Error('Invalid registration response');
        const message=`Saved ${result.rows} observations as a new project dataset. `+(result.workbench_activated
          ? 'The saved dataset is active.' : 'The saved dataset was not activated. '+(result.workbench_activation_error||'Select it explicitly.'));
        return {message,links:[['Open saved dataset',result.source_url],['View provenance',result.provenance_url],
          ['Select saved dataset',result.workbench_dataset_url||result.experiment_url],['Open Feature Profiling',result.workbench_feature_url]]
          .filter(([,url])=>typeof url==='string'&&url.startsWith('/')&&!url.startsWith('//'))};
      } : undefined,
      allowDuration:true,
    })).catch(error=>{ root.textContent = `Shared working matrix unavailable: ${error.message}`; });
})();
