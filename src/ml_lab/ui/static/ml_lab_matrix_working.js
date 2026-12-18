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
  const browserRoot = document.getElementById('hierarchical-matrix-browser');
  const viewerModule = browserRoot && root.dataset.sharedViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedViewerUrl) : Promise.resolve(null);
  Promise.all([import(root.dataset.sharedWorkbenchUrl), viewerModule,
               fetchJson(root.dataset.workbenchUrl)])
    .then(([shared, browser, initial]) => {
      let detachedViewer = null;
      let detachedPanel = null;
      const openDetachedArtifact = async artifact => {
        if(detachedViewer){detachedViewer.destroy();detachedViewer=null;}
        if(detachedPanel)detachedPanel.remove();
        detachedPanel = document.createElement('section');
        detachedPanel.className='panel hdm-detached-artifact';
        detachedPanel.setAttribute('aria-label','Detached subtree artifact');
        const title=document.createElement('h3');title.textContent='Detached subtree artifact (not saved)';
        const note=document.createElement('p');
        note.textContent='Selected complete subtrees are independent, in-memory JSON artifacts. No source changes or dataset registration. Export/import and durable publication follow in HDM-09.';
        const choices=document.createElement('div');choices.className='hdm-viewer-tabs';
        const detachedRoot=document.createElement('div');
        detachedPanel.append(title,note,choices,detachedRoot);
        browserRoot.insertAdjacentElement('afterend',detachedPanel);
        const showRoot=async index=>{
          if(detachedViewer)detachedViewer.destroy();
          const browse=request=>fetchJson(root.dataset.hierarchyUrl,{
            mode:'detached',artifact,browse:{...request,root_index:index},
          });
          detachedViewer=browser.mountHierarchicalMatrixViewer(detachedRoot,{
            open:browse,children:browse,table:browse,raw:browse,
          });
          await detachedViewer.inspect({source:artifact.derived_source,
            row_id:`extracted-root-${index}`,column_id:'value'});
        };
        for(let index=0;index<artifact.roots.length;index++){
          const choice=document.createElement('button');choice.type='button';
          choice.textContent=`Open ${artifact.roots[index].label} (${index+1}/${artifact.roots.length})`;
          choice.addEventListener('click',()=>{showRoot(index).catch(error=>{note.textContent=error.message;});});
          choices.append(choice);
        }
        await showRoot(0);
      };
      const viewer = browser ? browser.mountHierarchicalMatrixViewer(browserRoot, {
        open: request => fetchJson(root.dataset.hierarchyUrl, request),
        children: request => fetchJson(root.dataset.hierarchyUrl, request),
        table: request => fetchJson(root.dataset.hierarchyUrl, request),
        raw: request => fetchJson(root.dataset.hierarchyUrl, request),
        previewSelection: request => fetchJson(root.dataset.hierarchyUrl, request),
        extractSelection: request => fetchJson(root.dataset.hierarchyUrl, request),
        onExtracted: openDetachedArtifact,
      }) : null;
      return shared.mountMatrixWorkbench(root, {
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
      onInspect:viewer ? selection=>viewer.inspect(selection) : undefined,
    });
    }).catch(error=>{ root.textContent = `Shared working matrix unavailable: ${error.message}`; });
})();
