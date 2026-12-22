/* SU-04 / WCS-12: ML_Lab owner/controller; PAH_Shared draws the actual graph.
 * Local-only, no scientific computation or persistence. Every load verifies
 * the source's original fingerprint again on the ML_Lab route.
 */
(() => {
  'use strict';
  const root = document.querySelector('[data-mlwb-shared-graph]');
  if (!root) return;
  const button = root.querySelector('[data-graph-action="open"]');
  const surface = root.querySelector('[data-graph-surface]');
  const status = root.querySelector('[data-graph-status]');
  const inspector = root.querySelector('[data-graph-inspector]');
  const rows = root.querySelector('[data-graph-rows]');
  const controls = root.querySelector('[data-graph-controls]');
  const recordSearch = root.querySelector('[data-graph-row-search]');
  const recordCount = root.querySelector('[data-graph-row-count]');
  const contextControls = root.querySelector('[data-graph-context-controls]');
  const contextPanel = root.querySelector('[data-graph-context-panel]');
  const nodeContext = root.querySelector('[data-graph-node-context]');
  const populationActions = root.querySelector('[data-graph-population-actions]');
  const populationStatus = root.querySelector('[data-graph-population-status]');
  const populationFilter = root.querySelector('[data-graph-row-population]');
  const hierarchyFilter = root.querySelector('[data-graph-row-hierarchy]');
  const hierarchyStatus = root.querySelector('[data-graph-hierarchy-status]');
  const focusField = document.querySelector('[data-graph-population-form] [name="focus_node"]');
  let selectedNode = null;
  let initialFocus = root.dataset.graphFocusNode || null;
  let viewer = null;
  let workbench = null;
  // Source-owned hierarchy/metric styles and inspectors stay in this document.
  // The HIA full-workspace popout remains the source graph's new-window action.
  const legacyActions = ['fit', 'zoom-in', 'zoom-out', 'overview', 'context', 'previous-page', 'next-page'];
  function showLegacyControls(show) {
    for (const name of legacyActions) {
      const control = root.querySelector(`[data-graph-action="${name}"]`);
      if (control) control.hidden = !show;
    }
  }
  let snapshot = null;
  let graphModule = null;
  let busy = false;
  let recordPage = 0;
  const RECORD_PAGE_SIZE = 80;

  const say = text => { status.textContent = text; };
  const reset = () => {
    if (workbench) workbench.destroy();
    else if (viewer) viewer.destroy();
    workbench = viewer = null;
    showLegacyControls(true);
    snapshot = null;
    graphModule = null;
    surface.replaceChildren();
    surface.hidden = true;
    inspector.textContent = 'Select a graph node or edge to inspect its original metadata.';
    rows.replaceChildren();
    controls.hidden = true;
    recordPage = 0;
    if(recordSearch) recordSearch.value = '';
    if(populationFilter) {populationFilter.replaceChildren(new Option('All source records', ''));}
    selectedNode = null;
    if (hierarchyFilter) { hierarchyFilter.value = ''; hierarchyFilter.disabled = true; }
    if (hierarchyStatus) hierarchyStatus.textContent = '';
    if (focusField) focusField.value = '';
    if(contextControls) contextControls.hidden = true;
    if(contextPanel) contextPanel.hidden = true;
    if(nodeContext) nodeContext.textContent = 'Select a node to inspect its structural context.';
    populationActions?.replaceChildren();
    root.dispatchEvent(new CustomEvent('mlwb:source-reset'));
  };
  function inspect({source_revision, kind, id}) {
    if (!snapshot || source_revision !== snapshot.view.source_revision) {
      inspector.textContent = 'Source revision changed; reload the original structure.';
      return;
    }
    decorateNodes(viewer?.coverage);
    root.dispatchEvent(new CustomEvent('mlwb:graph-select', {detail: {source_revision, kind, id}}));
    const record = snapshot.inspector?.[kind === 'node' ? 'nodes' : 'edges']?.[id];
    inspector.textContent = record ? JSON.stringify(record, null, 2)
      : 'This display summary has no original source record.';
    selectedNode = kind === 'node' && record && nodeInfo(id) ? id : null;
    if (focusField) focusField.value = selectedNode || '';
    updateHierarchyChoices();
    if (hierarchyFilter && hierarchyFilter.value) {
      recordPage = 0;
      renderRows(graphModule, snapshot.view);
    }
    renderNodeContext(kind, id, record);
  }
  function nodeInfo(id) {
    const nodes = snapshot?.hierarchy_context?.nodes;
    return nodes && Object.hasOwn(nodes, id) ? nodes[id] : null;
  }
  function isHierarchy() {
    return ['tree','forest','dag'].includes(snapshot?.hierarchy_context?.topology);
  }
  function updateHierarchyChoices() {
    if (!hierarchyFilter) return;
    const hierarchical = isHierarchy();
    hierarchyFilter.disabled = !hierarchical;
    for (const option of hierarchyFilter.options) {
      option.disabled = !!option.value && (!hierarchical || (option.value !== 'roots' && !selectedNode));
    }
    if (hierarchyFilter.selectedOptions[0]?.disabled) {
      hierarchyFilter.value = '';
      recordPage = 0;
      if (snapshot) renderRows(graphModule, snapshot.view);
    }
  }
  function hierarchyMembers() {
    const mode = hierarchyFilter?.value;
    if (!mode || !isHierarchy()) return null;
    const nodes = snapshot.hierarchy_context.nodes;
    if (mode === 'roots') return new Set(Object.keys(nodes).filter(id => !nodes[id].incoming.length));
    const info = nodeInfo(selectedNode);
    if (!info) return new Set();
    if (mode === 'parents') return new Set(info.incoming);
    if (mode === 'children') return new Set(info.outgoing);
    if (mode === 'level') return new Set(Object.keys(nodes).filter(id => nodes[id].level === info.level));
    // Traverse the complete verified adjacency, not the visible graph page.
    // In a DAG a shared descendant can be reached from several parents.
    const direction = mode === 'ancestors' ? 'incoming' : 'outgoing';
    const visited = new Set([selectedNode]), stack = [...info[direction]];
    while (stack.length) {
      const id = stack.pop();
      if (visited.has(id)) continue;
      visited.add(id);
      for (const neighbor of nodes[id][direction]) if (!visited.has(neighbor)) stack.push(neighbor);
    }
    visited.delete(selectedNode);
    return visited;
  }
  function populationIds(info) {
    return new Set([...(info?.anchors || []), ...(info?.bindings || []).map(b=>b.population_id).filter(x=>x!==null)]);
  }
  function renderNodeContext(kind, id, record) {
    if (!nodeContext) return;
    nodeContext.replaceChildren();
    populationActions?.replaceChildren();
    const line = (label, value) => {
      const p = document.createElement('p');
      const strong = document.createElement('strong');
      strong.textContent = label + ': ';
      p.append(strong, String(value)); nodeContext.append(p);
    };
    if (!record) { nodeContext.textContent = 'Display summary only.'; return; }
    line('Source label', record.label || id);
    line('Source ID', id);
    line('Source kind', record.kind);
    if(Array.isArray(record.attributes?.path_segments)) line('Header path', record.attributes.path_segments.join(' › '));
    if (kind === 'edge') {
      line('Source endpoint', record.source_id); line('Target endpoint', record.target_id);
      line('Interpretation', 'Original source edge; no statistical estimate'); return;
    }
    const info = nodeInfo(id);
    if (!info) { line('Bindings', 'No declared display context'); return; }
    line('Structural level', info.level ?? 'Not applicable');
    line('Source incidence (incoming / outgoing)', `${info.incoming.length} / ${info.outgoing.length}`);
    line('Population anchors', info.anchors.join(', ') || 'None declared');
    line('Selected population variables', info.eligible_variables.join(', ') || 'None eligible by declared binding');
    line('Declared bindings', info.bindings.map(b=>`${b.population_id ?? 'current source'}: ${b.variable_id}${b.direct?'':' (merged / non-atomic)'}`).join('; ') || 'None declared');
    const populations = snapshot.population_context?.populations || [];
    for (const pid of populationIds(info)) {
      const pop = populations.find(p=>p.id===pid);
      if (!pop) continue;
      line('Population ' + pid, `${pop.records} records · ${pop.observation_unit || 'observation unit not supplied'} · ${pop.coverage} default coverage`);
      if (pid === snapshot.population_context.selected || !populationActions) continue;
      const form = document.querySelector('[data-graph-population-form]');
      if (!form) continue;
      const switchButton = document.createElement('button');
      switchButton.type = 'button'; switchButton.className = 'button secondary';
      switchButton.textContent = `Analyze ${pid}`;
      switchButton.addEventListener('click',()=>{
        const select = form.querySelector('[name="population_id"]');
        const submit = form.querySelector('[name="action"][value="select_population"]');
        if (select && submit && Array.from(select.options).some(o=>o.value===pid)) {
          select.value=pid; form.requestSubmit(submit);
        }
      });
      populationActions.append(switchButton);
    }
    line('Statistical estimates', 'Not computed by source selection. Use the contextual scientific inspector below.');
  }
  function decorateNodes(coverage = viewer?.coverage) {
    if (!snapshot || coverage?.scope === 'collapsed') return;
    for (const item of surface.querySelectorAll('.pah-ig-node[data-node-id]')) {
      const id=item.getAttribute('data-node-id');
      const info=nodeInfo(id);
      if (!info) continue;
      item.dataset.mlwbHierarchyRole=info.role;
      item.toggleAttribute('data-mlwb-population-anchor', info.anchors.length>0);
      const title=item.querySelector('title');
      const original=snapshot.inspector.nodes[id];
      const label=`${original?.label || id} · ID: ${id} · ${info.role==='active_observed'?'selected population binding':info.role.replaceAll('_',' ')}${info.anchors.length?' · anchors: '+info.anchors.join(', '):''}`;
      if(title) title.textContent=label;
      item.setAttribute('aria-label', label);
    }
  }
  function configureContext(payload) {
    if(contextControls) contextControls.hidden=false;
    if(contextPanel) contextPanel.hidden=false;
    const populations=payload.population_context?.populations || [];
    if(populationFilter) for(const p of populations) populationFilter.append(new Option(p.id,p.id));
    if(populationStatus) populationStatus.textContent = populations.length ?
      `Analysis population: ${payload.population_context.selected}. Anchors and variable bindings are declared; ancestry does not imply population membership.` :
      payload.hierarchy_context?.mapping_declared ? 'Source-specific declared bindings shown. No estimates computed.' :
      'No verified node-to-column mapping supplied. Manual binding remains available; unmapped nodes are not asserted to be unobserved.';
    updateHierarchyChoices();
    decorateNodes();
  }
  function exportSource() {
    if(!snapshot) return;
    const blob=new Blob([JSON.stringify(snapshot,null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob), link=document.createElement('a');
    link.href=url;link.download='ml-lab-source-graph-complete.json';document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  }
  function renderRows(_module, view) {
    // Do not allocate another full copy of the graph's records just to render
    // the selector. A page and optional search expose the entire source set.
    rows.replaceChildren();
    const query = (recordSearch?.value || '').trim().toLocaleLowerCase();
    const sources = [
      ['node', view.nodes || []], ['edge', view.edges || []],
    ];
    const chosenPopulation = populationFilter?.value || '';
    const hierarchy = hierarchyMembers();
    if (hierarchyStatus) hierarchyStatus.textContent = hierarchy === null ?
      'Browse all original records. Select a node to navigate its hierarchy.' :
      `${hierarchy.size} structural nodes in ${hierarchyFilter.selectedOptions[0].textContent}${selectedNode && hierarchyFilter.value !== 'roots' ? ' · focus ' + selectedNode : ''}. Search and population filters may narrow this list only.`;
    const matches = (kind, record) => {
      const info = kind === 'node' ? nodeInfo(record.id) : null;
      if(hierarchy !== null && (kind !== 'node' || !hierarchy.has(record.id))) return false;
      if(chosenPopulation && !populationIds(info).has(chosenPopulation)) return false;
      return !query || [kind,record.id,record.label,record.kind,record.source,record.target,
        ...(info?.anchors || []), ...(info?.bindings || []).flatMap(b=>[b.population_id,b.variable_id])]
        .some(value => String(value??'').toLocaleLowerCase().includes(query));
    };
    let count=0;
    for (const [kind, collection] of sources) for(const entry of collection) {
      if(matches(kind,entry)) count++;
    }
    const pages=Math.max(1,Math.ceil(count/RECORD_PAGE_SIZE));
    recordPage=Math.min(recordPage,pages-1);
    const first=recordPage*RECORD_PAGE_SIZE,last=first+RECORD_PAGE_SIZE;
    let position=0;
    for (const [kind, collection] of sources) {
      for(const record of collection) {
        if(!matches(kind,record)) continue;
        const index=position++;
        if(index<first || index>=last) continue;
        const entry=document.createElement('button');
        entry.type='button';entry.className='button secondary mlwb-graph-row';
        entry.textContent=`${kind} · ${record.label||record.kind||record.id} (${record.id})`;
        entry.addEventListener('click',()=>viewer?.select(kind,record.id,{recenter:true}));
        rows.appendChild(entry);
      }
    }
    recordCount.textContent = `Source records ${count?first+1:0}–${Math.min(last,count)} of ${count} · page ${recordPage+1}/${pages}. No records discarded.`;
    for(const [name,disabled] of [['previous-records',recordPage===0],['next-records',recordPage+1>=pages]]) {
      const button=root.querySelector(`[data-graph-action="${name}"]`);
      if(button) button.disabled=disabled;
    }
  }

  async function open() {
    if (busy) return;
    busy = true;
    const finishFeedback = window.MLLabFeedback?.begin(root, 'Verifying source and loading graph…');
    let feedbackError;
    button.disabled = true;
    reset();
    say('Verifying selected source and loading shared graph…');
    try {
      const response = await fetch(root.dataset.graphPayloadUrl, {
        method: 'GET', cache: 'no-store', credentials: 'same-origin',
        headers: {'Accept': 'application/json'}
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Selected structure no longer available');
      const module = await import(root.dataset.graphModuleUrl);
      try {
        module.validateInteractiveGraphView(payload.view);
      } catch (error) {
        // This is a signature of the pre-GRAPH-SCALE-01 PAH_Shared module.
        // Tell the user which *served* module to inspect. A Git/source or
        // PAH host-venv version check cannot verify the separate ML_Lab runtime.
        if (/array missing or exceeds (5000|15000)/.test(String(error?.message))) {
          throw new Error(`ML_Lab loaded an obsolete PAH_Shared graph module at ${root.dataset.graphModuleUrl}. Check the actual served asset and restart the ML_Lab runtime, not the scientific job.`);
        }
        throw error;
      }
      button.hidden = true;
      snapshot = payload;
      graphModule = module;
      surface.hidden = false;
      const options = {
        onSelect: inspect,
        onViewportChange: ({coverage}) => {
          const page = coverage.page_count > 1 ? ` · group page ${coverage.page_index+1}/${coverage.page_count}` : '';
          const edgePage = coverage.edge_page_count > 1 ? ` · edge page ${coverage.edge_page_index+1}/${coverage.edge_page_count}` : '';
          decorateNodes(coverage);
          root.dispatchEvent(new CustomEvent('mlwb:graph-viewport', {detail:{coverage}}));
          const progress = coverage.scope === 'viewport' ? ` · ${coverage.rendering ? 'Rendering' : 'Ready'} ${coverage.rendered_nodes + coverage.rendered_edges}/${coverage.target_nodes + coverage.target_edges} viewport candidates` : '';
          say(`Verified ${payload.view.source_revision.slice(0, 24)}… · ${coverage.scope} display · ${coverage.rendered_nodes} visual nodes / ${coverage.total_nodes} original nodes · ${coverage.rendered_edges} visual edges / ${coverage.total_edges} original edges${page}${edgePage}${progress}. No source records discarded.${typeof module.mountInteractiveGraphWorkbench === 'function' ? '' : ' Basic shared viewer: update the local PAH_Shared package to enable workbench controls.'}`);
        },
      };
      if (typeof module.mountInteractiveGraphWorkbench === 'function') {
        workbench = module.mountInteractiveGraphWorkbench(surface, payload.view, {
          ...options, allowProgressiveRendering: true, allowDetach: false,
          onError: error => say(`Shared graph operation failed: ${error.message}`),
        });
        viewer = workbench.viewer;
      } else {
        viewer = module.mountInteractiveGraph(surface, payload.view, options);
      }
      showLegacyControls(!workbench);
      controls.hidden = false;
      configureContext(payload);
      root.dispatchEvent(new CustomEvent('mlwb:source-open', {detail: {payload, module, viewer}}));
      renderRows(module, payload.view);
      viewer.fit();
      // Restore only the owner-validated node from a population transition.
      // Emit the normal selection event so every scientific inspector rebinds.
      if (initialFocus && nodeInfo(initialFocus)) viewer.select('node', initialFocus, {recenter:true});
      initialFocus = null;
    } catch (error) {
      reset();
      button.hidden = false;
      feedbackError = `Graph preview unavailable: ${error.message}`;
      say(feedbackError);
    } finally {
      finishFeedback?.(feedbackError);
      busy = false;
      button.disabled = false;
    }
  }
  // Only owner-verified column bindings may attach empirical measurements
  // to source nodes. Preserve the source topology and original identities.
  root.addEventListener('mlwb:network-source-overlay', event => {
    const data = event.detail;
    if (!viewer || !snapshot || !graphModule || data?.source_revision !== snapshot.view.source_revision) return;
    const overlays = {...snapshot.view.overlays, nodes: data.nodes || {}};
    const view = {...snapshot.view, overlays};
    try {
      graphModule.validateInteractiveGraphView(view);
      viewer.update(view, {preserveSelection:true});
    } catch (error) {
      say(`Network overlay unavailable: ${error.message}`);
    }
  });
  root.addEventListener('mlwb:sandbox-overlay', event => {
    const data = event.detail;
    if (!viewer || !snapshot || !graphModule ||
        data?.source_revision !== snapshot.view.source_revision ||
        !snapshot.inspector?.nodes?.[data.node_id]) return;
    // The original graph and revision are untouched. This is a detached,
    // owner-calculated statistical node overlay accepted by PAH_Shared.
    const view = {...snapshot.view, overlays: {
      nodes: {[data.node_id]: data.graph_overlay.overlay}, edges: {},
    }};
    graphModule.validateInteractiveGraphView(view);
    viewer.update(view, {preserveSelection:true});
    viewer.select('node', data.node_id);
  });
  root.addEventListener('mlwb:source-focus', event => {
    if (viewer && typeof event.detail?.node_id === 'string' && nodeInfo(event.detail.node_id)) viewer.select('node', event.detail.node_id, {recenter:true});
  });
  button.addEventListener('click', open);
  // Defer automatic opening until all HIA/sandbox listeners are installed.
  // The popout controller already opens explicitly; do not launch twice.
  if(root.hasAttribute('data-graph-auto-open') && new URLSearchParams(window.location.search).get('hia_popout') !== '1') {
    const autoOpen=()=>{if(!viewer && !busy && !root.closest('[data-mlwb-folded]')) open();};
    if(document.readyState==='complete') autoOpen();
    else window.addEventListener('load',autoOpen,{once:true});
  }
  hierarchyFilter?.addEventListener('change',()=>{
    if(snapshot){recordPage=0;renderRows(graphModule,snapshot.view);}
  });
  populationFilter?.addEventListener('change',()=>{
    if(snapshot){recordPage=0;renderRows(graphModule,snapshot.view);}
  });
  recordSearch?.addEventListener('input',()=>{
    if (!snapshot) return;
    recordPage=0;renderRows(graphModule,snapshot.view);
  });
  root.addEventListener('click', event => {
    const action = event.target.closest('[data-graph-action]')?.dataset.graphAction;
    if (!viewer || !action || action === 'open') return;
    if (action === 'fit') viewer.fit();
    if (action === 'zoom-in') viewer.zoom(1.25);
    if (action === 'zoom-out') viewer.zoom(0.8);
    if (action === 'overview') viewer.overview();
    if (action === 'next-page') viewer.nextPage();
    if (action === 'previous-page') viewer.previousPage();
    if (action === 'previous-records') {recordPage=Math.max(0,recordPage-1);renderRows(graphModule,snapshot.view);}
    if (action === 'next-records') {recordPage++;renderRows(graphModule,snapshot.view);}
    if (action === 'context') viewer.context();
    if (action === 'export') exportSource();
    if (action === 'close') { reset(); say('Graph preview closed. No source data changed.'); }
  });
})();
