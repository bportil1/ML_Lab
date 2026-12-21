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
  const childModule = browserRoot && root.dataset.sharedChildViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedChildViewerUrl) : Promise.resolve(null);
  const projectionModule = browserRoot && root.dataset.sharedProjectionViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedProjectionViewerUrl) : Promise.resolve(null);
  Promise.all([import(root.dataset.sharedWorkbenchUrl), viewerModule, childModule, projectionModule,
               fetchJson(root.dataset.workbenchUrl)])
    .then(([shared, browser, childBrowser, projectionBrowser, initial]) => {
      let detachedViewer = null;
      let detachedPanel = null;
      let childViewer = null;
      let childCellViewer = null;
      let projectionViewer = null;
      let projectionCellViewer = null;
      let publishedCellViewer = null;
      const savedPanel=document.createElement('section');savedPanel.className='panel';
      savedPanel.setAttribute('aria-label','Saved hierarchical DataMatrices');
      const savedHeading=document.createElement('h3');savedHeading.textContent='Saved hierarchical DataMatrices';
      const refreshSavedButton=document.createElement('button');refreshSavedButton.type='button';
      refreshSavedButton.textContent='Load saved hierarchies';
      const savedList=document.createElement('div');
      savedPanel.append(savedHeading,refreshSavedButton,savedList);
      browserRoot.insertAdjacentElement('afterend',savedPanel);
      const openDetachedArtifact = async artifact => {
        if(detachedViewer){detachedViewer.destroy();detachedViewer=null;}
        if(childViewer){childViewer.destroy();childViewer=null;}
        if(childCellViewer){childCellViewer.destroy();childCellViewer=null;}
        if(projectionViewer){projectionViewer.destroy();projectionViewer=null;}
        if(projectionCellViewer){projectionCellViewer.destroy();projectionCellViewer=null;}
        if(publishedCellViewer){publishedCellViewer.destroy();publishedCellViewer=null;}
        if(detachedPanel)detachedPanel.remove();
        detachedPanel = document.createElement('section');
        detachedPanel.className='panel hdm-detached-artifact';
        detachedPanel.setAttribute('aria-label','Detached subtree artifact');
        const title=document.createElement('h3');title.textContent='Detached subtree artifact (not saved)';
        const note=document.createElement('p');
        note.textContent='Detached artifacts remain read-only until explicitly saved to this project. Nested values and source provenance are preserved.';
        const choices=document.createElement('div');choices.className='hdm-viewer-tabs';
        const publication=document.createElement('div');publication.className='hdm-viewer-tabs';
        const saveStatus=document.createElement('p');saveStatus.setAttribute('role','status');
        let selectedRoot=0;
        const fmtLabel=document.createElement('label');fmtLabel.textContent='Additional flat export: ';
        const fmt=document.createElement('select');
        [['','Typed bundle only'],['csv','CSV (nested values as JSON)'],['tsv','TSV (nested values as JSON)']].forEach(([value,title])=>{
          const option=document.createElement('option');option.value=value;option.textContent=title;fmt.append(option);
        });fmtLabel.append(fmt);
        publication.append(fmtLabel);
        const save=async kind=>{
          if(!root.dataset.hierarchyPublishUrl)throw Error('Project publication endpoint unavailable');
          let plan=null;
          if(kind==='projection'){
            plan=projectionViewer?.getState()?.plan;
            if(!plan)throw Error('Preview or materialize a projection before saving it.');
          }
          const receipt=await fetchJson(root.dataset.hierarchyPublishUrl,{
            artifact,kind,root_index:kind==='child'?selectedRoot:null,plan,
            companion_format:fmt.value||null,nested:fmt.value?'json':'reject',
          });
          if(receipt.schema!=='ml-lab.hierarchical-publication-receipt@1'||!receipt.open_url)
            throw Error('Unexpected hierarchical publication receipt');
          saveStatus.replaceChildren();
          const message=document.createElement('span');
          message.textContent=`Saved ${kind} in the active project (${receipt.rows??'structured'} records). `;
          const reopen=document.createElement('button');reopen.type='button';reopen.textContent='Reopen saved hierarchy';
          reopen.addEventListener('click',async()=>{
            try{await openSavedHierarchy(receipt.open_url);}catch(err){saveStatus.textContent=err.message;}
          });saveStatus.append(message,reopen);
        };
        const saveButton=(label,kind)=>{
          const button=document.createElement('button');button.type='button';button.textContent=label;
          button.addEventListener('click',async()=>{
            button.disabled=true;saveStatus.textContent='Saving derived hierarchy to project…';
            try{await save(kind);}catch(err){saveStatus.textContent=err.message;}
            finally{button.disabled=false;}
          });publication.append(button);
        };
        saveButton('Save extracted hierarchy','extraction');
        saveButton('Save child DataMatrix','child');
        saveButton('Save selected projection','projection');
        const detachedRoot=document.createElement('div');
        const childRoot=document.createElement('section');
        childRoot.setAttribute('aria-label','Child DataMatrix');
        const childBrowserRoot=document.createElement('section');
        childBrowserRoot.setAttribute('aria-label','Nested child cell browser');
        const projectionRoot=document.createElement('section');
        projectionRoot.setAttribute('aria-label','Subtree projection');
        const projectionBrowserRoot=document.createElement('section');
        projectionBrowserRoot.setAttribute('aria-label','Projected cell browser');
        detachedPanel.append(title,note,choices,publication,saveStatus,detachedRoot,childRoot,childBrowserRoot,projectionRoot,projectionBrowserRoot);
        browserRoot.insertAdjacentElement('afterend',detachedPanel);
        const showRoot=async index=>{
          selectedRoot=index;
          if(detachedViewer)detachedViewer.destroy();
          if(childViewer){childViewer.destroy();childViewer=null;}
          if(childCellViewer){childCellViewer.destroy();childCellViewer=null;}
          if(projectionViewer){projectionViewer.destroy();projectionViewer=null;}
          if(projectionCellViewer){projectionCellViewer.destroy();projectionCellViewer=null;}
          const browse=request=>fetchJson(root.dataset.hierarchyUrl,{
            mode:'detached',artifact,browse:{...request,root_index:index},
          });
          detachedViewer=browser.mountHierarchicalMatrixViewer(detachedRoot,{
            open:browse,children:browse,table:browse,raw:browse,
          });
          await detachedViewer.inspect({source:artifact.derived_source,
            row_id:`extracted-root-${index}`,column_id:'value'});
          if(childBrowser && ['array','object'].includes(artifact.roots[index].kind)){
            childViewer=childBrowser.mountHierarchicalChildMatrixViewer(childRoot,{
              preview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_preview',artifact,root_index:index,offset:request.offset,limit:request.limit}),
              materialize:()=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_materialize',artifact,root_index:index}),
              inspectCell:async selection=>{
                if(childCellViewer)childCellViewer.destroy();
                const cellBrowse=request=>fetchJson(root.dataset.hierarchyUrl,{
                  mode:'child_browse',artifact,root_index:index,
                  row_segment:selection.row_segment,column_key:selection.column_key,browse:request,
                });
                childCellViewer=browser.mountHierarchicalMatrixViewer(childBrowserRoot,{
                  open:cellBrowse,children:cellBrowse,table:cellBrowse,raw:cellBrowse,
                });
                await childCellViewer.inspect({source:selection.source,
                  row_id:selection.row_id,column_id:selection.column_id});
              },
            });
            await childViewer.open({artifact,rootIndex:index});
          }else{childRoot.replaceChildren();childBrowserRoot.replaceChildren();}
          if(projectionBrowser && childBrowser && ['array','object'].includes(artifact.roots[index].kind)){
            projectionViewer=projectionBrowser.mountHierarchicalProjectionViewer(projectionRoot,{
              rootPreview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_preview',artifact,root_index:request.rootIndex,
                offset:request.offset,limit:request.limit}),
              preview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'projection_preview',...request}),
              materialize:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'projection_materialize',...request}),
              inspectCell:async selection=>{
                if(projectionCellViewer)projectionCellViewer.destroy();
                const cellBrowse=request=>fetchJson(root.dataset.hierarchyUrl,{
                  mode:'projection_browse',artifact,plan:selection.plan,
                  root_index:selection.root_index,row_segment:selection.row_segment,
                  column_key:selection.column_key,browse:request,
                });
                projectionCellViewer=browser.mountHierarchicalMatrixViewer(projectionBrowserRoot,{
                  open:cellBrowse,children:cellBrowse,table:cellBrowse,raw:cellBrowse,
                });
                await projectionCellViewer.inspect({source:selection.source,
                  row_id:selection.row_id,column_id:selection.column_id});
              },
            });
            await projectionViewer.open({extraction:artifact,rootIndex:index});
          }else{projectionRoot.replaceChildren();projectionBrowserRoot.replaceChildren();}
        };
        for(let index=0;index<artifact.roots.length;index++){
          const choice=document.createElement('button');choice.type='button';
          choice.textContent=`Open ${artifact.roots[index].label} (${index+1}/${artifact.roots.length})`;
          choice.addEventListener('click',()=>{showRoot(index).catch(error=>{note.textContent=error.message;});});
          choices.append(choice);
        }
        await showRoot(0);
      };
      const openSavedHierarchy=async url=>{
        const loaded=await fetchJson(url);
        if(loaded.schema!=='ml-lab.hierarchical-open-published@1'||!loaded.bundle?.extraction)
          throw Error('Invalid published hierarchical artifact');
        const bundle=loaded.bundle;
        await openDetachedArtifact(bundle.extraction);
        if(!bundle.matrix)return;
        const matrix=bundle.matrix;
        const panel=document.createElement('section');panel.className='panel';
        panel.setAttribute('aria-label','Published derived DataMatrix');
        const title=document.createElement('h3');title.textContent=`Published ${bundle.kind} DataMatrix`;
        const subtitle=document.createElement('p');
        subtitle.textContent=`${matrix.row_count} rows · ${matrix.columns.length} columns · original order preserved · read-only`;
        const tableRoot=document.createElement('div'),cellRoot=document.createElement('section');
        panel.append(title,subtitle,tableRoot,cellRoot);detachedPanel.append(panel);
        let offset=0;const pageSize=40;
        const render=()=>{
          const table=document.createElement('table');const head=document.createElement('thead');
          const header=document.createElement('tr');
          const h=document.createElement('th');h.textContent='Record';header.append(h);
          for(const column of matrix.columns){const h=document.createElement('th');h.textContent=column.title;header.append(h);}
          head.append(header);table.append(head);
          const body=document.createElement('tbody');
          for(const row of matrix.rows.slice(offset,offset+pageSize)){
            const tr=document.createElement('tr');const index=document.createElement('th');
            index.textContent=row.label;tr.append(index);
            for(const column of matrix.columns){
              const cell=row.cells[column.id],td=document.createElement('td');
              if(cell.state==='absent')td.textContent='— (absent)';
              else if(cell.kind==='null')td.textContent='null';
              else if(cell.kind==='array'||cell.kind==='object')td.textContent=`${cell.kind} · `;
              else if(cell.kind==='string'){
                try{td.textContent=JSON.parse(cell.json_text);}catch{td.textContent=cell.json_text;}
              }else td.textContent=cell.json_text;
              if(cell.state==='present'){
                const inspect=document.createElement('button');inspect.type='button';inspect.textContent='Inspect';
                inspect.addEventListener('click',async()=>{
                  try{
                    if(publishedCellViewer){publishedCellViewer.destroy();publishedCellViewer=null;}
                    const operation=bundle.kind==='projection'?'projection_browse':'child_browse';
                    const request=inner=>fetchJson(url,{
                      mode:operation,root_index:bundle.kind==='child'?bundle.root_index:row.root_index,
                      row_segment:row.segment,column_key:column.key,browse:inner,
                    });
                    publishedCellViewer=browser.mountHierarchicalMatrixViewer(cellRoot,{
                      open:request,children:request,table:request,raw:request,
                    });
                    await publishedCellViewer.inspect({source:matrix.source,row_id:row.id,column_id:column.id});
                  }catch(err){subtitle.textContent=err.message;}
                });td.append(inspect);
              }tr.append(td);
            }body.append(tr);
          }table.append(body);
          const nav=document.createElement('div');nav.className='hdm-viewer-tabs';
          const prev=document.createElement('button');prev.type='button';prev.textContent='Previous';
          prev.disabled=offset===0;prev.onclick=()=>{offset=Math.max(0,offset-pageSize);render();};
          const next=document.createElement('button');next.type='button';next.textContent='Next';
          next.disabled=offset+pageSize>=matrix.rows.length;
          next.onclick=()=>{offset+=pageSize;render();};
          const range=document.createElement('span');range.textContent=`${offset+1}–${Math.min(offset+pageSize,matrix.rows.length)} of ${matrix.rows.length}`;
          nav.append(prev,range,next);tableRoot.replaceChildren(table,nav);
        };render();
      };
      refreshSavedButton.addEventListener('click',async()=>{
        if(!root.dataset.hierarchyInventoryUrl){savedList.textContent='Project inventory unavailable';return;}
        refreshSavedButton.disabled=true;savedList.textContent='Reading project-local hierarchies…';
        try{
          const report=await fetchJson(root.dataset.hierarchyInventoryUrl);
          if(report.schema!=='ml-lab.hierarchical-publication-inventory@1')throw Error('Invalid inventory response');
          savedList.replaceChildren();
          if(!report.items.length)savedList.textContent='No published hierarchical DataMatrices in this project.';
          for(const item of report.items){
            const entry=document.createElement('div');
            if(item.status!=='verified')entry.textContent=`Invalid publication: ${item.error}`;
            else{
              const open=document.createElement('button');open.type='button';
              open.textContent=`Open ${item.kind} · ${item.rows??'structured'} records`;
              open.addEventListener('click',()=>openSavedHierarchy(item.open_url).catch(err=>{entry.textContent=err.message;}));
              entry.append(open);
            }savedList.append(entry);
          }
        }catch(err){savedList.textContent=err.message;}
        finally{refreshSavedButton.disabled=false;}
      });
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
