/* Whole-network empirical information controller; scientific analysis is owned
 * by ML_Lab, presentation by the installed PAH_Shared matrix and graph engines.
 * Live and saved results are source SHA-bound. Never infer structural,
 * probabilistic, causal, or propagation edges from empirical MI/CMI.
 */
(() => {
  'use strict';
  const panel = document.querySelector('[data-mlwb-information-network]');
  if (!panel) return;
  const el = name => panel.querySelector(`[data-network-${name}]`);
  const action = name => panel.querySelector(`[data-network-action="${name}"]`);
  const status = text => { el('status').textContent = text; };
  const names = field => field.multiple ? Array.from(field.selectedOptions, x => x.value) : field.value.split(',').map(x => x.trim()).filter(Boolean);
  let result = null, module = null, viewer = null, busy = false, epoch = 0;
  let pairLookup = new Map(), nodeLookup = new Map();
  let workbench = null, displayedView = null, matrix = null, matrixModule = null;
  let selectedEvidence = null;
  const evidenceKey = (kind,id) => JSON.stringify([kind,id]);
  function selectionStatus(text) { if (el('selection-status')) el('selection-status').textContent = text; }
  function clearSelection() {
    selectedEvidence = null; matrix?.clear(); selectionStatus('');
    el('inspector').textContent = 'Select a graph node, link or matrix cell.';
    if (viewer && displayedView && viewer.selection) viewer.update(displayedView, {preserveSelection:false});
  }
  function syncGraphSelection() {
    if (!selectedEvidence) return;
    const {kind,id} = selectedEvidence;
    const present = kind === 'node' || result.view.edges.some(edge => edge.id === id);
    const visible = kind === 'node' || displayedView?.edges.some(edge => edge.id === id);
    if (!viewer || (association && !association.open)) {
      selectionStatus(present ? 'Evidence selected. Open the optional graph to see its corresponding record.' : 'Matrix-only evidence: no measured graph edge.');
      return;
    }
    if (present && visible) {
      if (viewer.selection?.kind !== kind || viewer.selection?.id !== id) viewer.select(kind,id,{recenter:true});
      selectionStatus('Corresponding graph record selected.');
    } else {
      if (viewer.selection) viewer.update(displayedView,{preserveSelection:false});
      selectionStatus(present ? 'Matrix-only selection at the current graph threshold.' : 'Matrix-only evidence: no measured graph edge.');
    }
  }
  function legacyControls(show) {
    for (const name of ['fit', 'overview']) action(name).hidden = !show;
  }
  const sourceRevision = panel.dataset.revision;
  const association = el('association-view');

  function reset() {
    if (workbench) workbench.destroy();
    else if (viewer) viewer.destroy();
    workbench = null;
    viewer = null;
    displayedView = null;
    legacyControls(true);
    el('surface').replaceChildren();
    el('graph-controls').hidden = true;
    el('results').hidden = true;
    matrix?.destroy(); matrix = null; el('matrix').replaceChildren();
    selectedEvidence = null; selectionStatus('');
    el('inspector').textContent = 'Select a graph node, link or matrix cell.';
    pairLookup.clear(); nodeLookup.clear();
    result = null; action('export').disabled = true;
    el('publication')?.replaceChildren();
  }
  function pretty(value) { return JSON.stringify(value, null, 2); }
  function inspect(kind, id) {
    const data = kind === 'edge' ? pairLookup.get(id) : nodeLookup.get(id);
    if (!data) return;
    selectedEvidence = {kind,id}; matrix?.select(evidenceKey(kind,id));
    el('inspector').textContent = pretty({
      record_type: kind === 'edge' ? 'empirical_association' : 'observed_variable',
      ...data,
      limitations: kind === 'edge'
        ? ['Observational, undirected association; not a causal, structural, or learned probabilistic edge.']
        : ['Original observed column, not necessarily an original structural node.'],
    });
  }
  function filteredView(threshold) {
    const original = result.view;
    const edges = original.edges.filter(edge => {
      const pair = pairLookup.get(edge.id);
      return pair && pair.status === 'ok' && pair.value_bits >= threshold;
    });
    const keys = new Set(edges.map(edge => edge.id));
    return {...original, edges,
      display:{...original.display, coverage:{scope:'filtered',
        total_nodes:original.nodes.length, total_edges:original.edges.length}},
      overlays:{nodes:original.overlays.nodes,
        edges:Object.fromEntries(Object.entries(original.overlays.edges)
          .filter(([key]) => keys.has(key)))}};
  }
  function renderGraph() {
    if (!result || (association && !association.open)) return;
    if (!module) {
      el('surface').textContent = `PAH_Shared interactive graph viewer unavailable. ${matrix ? 'The complete measured matrix remains available above.' : 'The complete report remains available for export.'} Install the shared renderer locally for graph visualization.`;
      return;
    }
    const threshold = Number(el('threshold').value);
    if (!Number.isFinite(threshold) || threshold < 0) {
      status('Display threshold must be a nonnegative finite number of bits.'); return;
    }
    const view = filteredView(threshold);
    try {
      module.validateInteractiveGraphView(view);
      if (!viewer) {
        const options = {
          onSelect: ({kind, id, source_revision}) => {
            if (source_revision === sourceRevision) { inspect(kind, id); selectionStatus(matrix ? 'Corresponding matrix evidence selected.' : 'Graph evidence selected; shared matrix unavailable.'); }
          },
        };
        // Prefer the canonical UI-12 workbench. Keep older shared packages
        // functional, but explicitly disclose their reduced presentation API.
        if (typeof module.mountInteractiveGraphWorkbench === 'function') {
          workbench = module.mountInteractiveGraphWorkbench(el('surface'), view, {
            ...options, allowProgressiveRendering: true,
            onError: error => status(`Shared graph operation failed: ${error.message}`),
          });
          viewer = workbench.viewer;
        } else {
          viewer = module.mountInteractiveGraph(el('surface'), view, options);
        }
        viewer.fit();
      } else viewer.update(view, {preserveSelection:true});
      displayedView = view;
      syncGraphSelection();
      legacyControls(!workbench);
      el('graph-controls').hidden = false;
      status(`Empirical network ready: ${view.edges.length} of ${result.view.edges.length} measured associations supplied to the graph at ≥ ${threshold} bits. ${matrix ? 'Matrix includes every attempted pair.' : 'Complete report available for export; shared matrix unavailable.'}${workbench ? '' : ' Basic shared viewer: update the local PAH_Shared package to enable the graph workbench.'}`);
    } catch (error) {
      status(`Shared graph rejected a view: ${error.message}`);
    }
  }
  function renderMatrix() {
    const {nodes,pairs} = result.report;
    let max = 0;
    const pairKey = (a,b) => JSON.stringify([a,b]);
    const byPair = new Map();
    for (const pair of pairs) {
      if (Number.isFinite(pair.value_bits)) max = Math.max(max,Math.abs(pair.value_bits));
      byPair.set(pairKey(pair.source_id,pair.target_id),pair);
      byPair.set(pairKey(pair.target_id,pair.source_id),pair);
    }
    const axes = nodes.map(node=>({id:node.id,label:node.variable_id}));
    matrix = matrixModule.mountReadonlyMatrix(el('matrix'), {
      rows:axes, columns:axes, cornerLabel:'Variable / variable',
      describeCell(a,b) {
        const same = a.id === b.id;
        const node = nodeLookup.get(a.id);
        const pair = same ? null : byPair.get(pairKey(a.id,b.id));
        const value = same ? node.entropy_bits : pair?.value_bits;
        const measured = Number.isFinite(value), id = same ? a.id : pair?.id;
        return {key:id === undefined ? null : evidenceKey(same?'node':'edge',id),
          text:measured?Number(value).toFixed(3):'—',
          title:same?`${a.label}: H(X) · n=${node.support}`:
            `${a.label} ↔ ${b.label} · n=${pair?.support ?? 0} · ${pair?.status ?? 'unavailable'}`,
          state:!measured?'unavailable':same?'diagonal':'measured',palette:'blue',
          strength:measured&&!same&&max>0?Math.min(4,Math.ceil(4*Math.abs(value)/max)):0};
      }
    }, {onSelect:({key})=>{const [kind,id]=JSON.parse(key); inspect(kind,id); syncGraphSelection();}});
  }
  async function compute() {
    if (busy) return;
    const token = ++epoch;
    busy = true; action('compute').disabled = true; reset();
    status('Computing all requested observed-variable pairs from the verified source. No sampling, edits, or jobs are started…');
    try {
      const bins = JSON.parse(el('bins').value || '{}');
      const payload = {
        source_revision: sourceRevision,
        variables: names(el('variables')),
        conditioning: names(el('conditioning')), bins,
        missing_policy: el('missing').value,
        min_samples: Number(el('min-samples').value),
        min_stratum_samples: Number(el('min-stratum').value),
      };
      const response = await fetch(panel.dataset.networkUrl, {
        method:'POST', credentials:'same-origin', cache:'no-store',
        headers:{'Content-Type':'application/json', 'Accept':'application/json',
                 'X-ML-Lab-Network':'explicit-analysis',
                 ...(el('publish')?.checked ? {'X-ML-Lab-Publish':'explicit-analysis-publication'} : {})},
        body:JSON.stringify(payload),
      });
      const data = await response.json();
      if (token !== epoch) return;
      if (!response.ok) throw new Error(data.error || `Network analysis failed (${response.status})`);
      if (data.source_revision !== sourceRevision || data.view.source_revision !== sourceRevision)
        throw new Error('Source changed while computing the network; reopen the file.');
      await showReport(data, token);
      if (token !== epoch) return;
      const publication = el('publication');
      if (publication && data.publication_error) publication.textContent = `Report computed but publication failed: ${data.publication_error}`;
      else if (publication && data.publication_url) {
        const link = document.createElement('a'); link.href = data.publication_url;
        link.textContent = 'Open saved information report'; publication.replaceChildren('Saved. ', link);
      }
    } catch (error) { if (token === epoch) { reset(); status(`Network unavailable: ${error.message}`); } }
    finally { busy = false; action('compute').disabled = false; }
  }
  async function showReport(data, token) {
    result = data;
    pairLookup = new Map(data.report.pairs.map(x => [x.id, x]));
    nodeLookup = new Map(data.report.nodes.map(x => [x.id, x]));
    el('results').hidden = false;
    el('summary').textContent = `${data.report.support.total_variables} variables · ${data.report.support.pairs_requested} pairs attempted · ${data.report.support.pairs_measured} measured · ${data.report.support.aligned_rows} aligned rows · ${data.report.metric} · source ${data.report.source_digest.slice(0, 24)}…`;
    const joint = data.report.joint_dependency;
    el('summary').textContent += joint.status === 'ok'
      ? ` · full-joint H=${joint.joint_entropy_bits.toFixed(3)} bits · total correlation=${joint.total_correlation_bits.toFixed(3)} bits (n=${joint.support})`
      : ` · full-joint dependency unavailable (${joint.reason})`;
    el('metadata').textContent = pretty({estimator:data.report.estimator,
      conditioning:data.report.conditioning, joint_dependency:data.report.joint_dependency,
      support:data.report.support,
      limitations:data.report.limitations, source_digest:data.report.source_digest});
    action('export').disabled = false;
    try {
      if (!matrixModule) matrixModule = await import(panel.dataset.sharedMatrixUrl);
      if (token !== epoch) return;
      renderMatrix();
      status('Information matrix ready. Every attempted pair is preserved.');
    } catch (error) {
      if (token !== epoch) return;
      status(`Shared read-only matrix unavailable: ${error.message}. The complete report is available for export; update PAH_Shared locally.`);
    }
    if (!association || association.open) await openAssociation();
  }
  // The matrix is the default analysis view. Mount the optional association
  // graph only when its disclosure is opened in the current view.
  async function openAssociation() {
    const token = epoch, current = result;
    if (!current || (association && !association.open)) return;
    if (!module && panel.dataset.sharedGraphUrl) {
      try { module = await import(panel.dataset.sharedGraphUrl); }
      catch (error) {
        if (token === epoch) status(`Shared graph unavailable: ${error.message}; full matrix available.`);
      }
    }
    if (token === epoch && result === current && (!association || association.open)) renderGraph();
  }
  association?.addEventListener('toggle', () => {
    if (association.open) openAssociation();
    else { workbench?.restore(); syncGraphSelection(); } // Preserve report selection while collapsed.
  });
  for (const name of ['variables','conditioning','bins','missing','min-samples','min-stratum']) el(name)?.addEventListener('change',()=>{
    epoch++; reset(); status('Settings changed. Compute explicitly.');
  });
  action('compute')?.addEventListener('click', compute);
  if (el('saved')) {
    const token = ++epoch;
    Promise.resolve().then(() => showReport(JSON.parse(el('saved').textContent), token))
      .catch(error => { reset(); status(`Saved report unavailable: ${error.message}`); });
  }
  el('threshold').addEventListener('change', renderGraph);
  action('fit').addEventListener('click', () => viewer?.fit());
  action('overview').addEventListener('click', () => viewer?.overview());
  action('clear').addEventListener('click', clearSelection);
  action('export').addEventListener('click', () => {
    if (!result) return;
    const data = new Blob([JSON.stringify({source_revision:result.source_revision,
      report:result.report}, null, 2)], {type:'application/json'});
    const url = URL.createObjectURL(data);
    const a = document.createElement('a'); a.href = url;
    a.download = 'ml_lab_whole_information_network.json'; a.click();
    URL.revokeObjectURL(url);
  });
})();
