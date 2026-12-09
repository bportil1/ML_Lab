/* Whole-network empirical information controller; scientific analysis is owned
 * by ML_Lab, visualization by the single installed PAH_Shared graph engine.
 * All results are ephemeral and source SHA-bound. Never infer structural,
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
  let workbench = null, displayedView = null;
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
    el('matrix').replaceChildren();
    el('inspector').textContent = 'Select a graph node, link or matrix cell.';
    pairLookup.clear(); nodeLookup.clear();
    result = null; action('export').disabled = true;
  }
  function pretty(value) { return JSON.stringify(value, null, 2); }
  function inspect(kind, id) {
    const data = kind === 'edge' ? pairLookup.get(id) : nodeLookup.get(id);
    if (!data) return;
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
      el('surface').textContent = 'PAH_Shared interactive graph viewer unavailable. The complete measured matrix remains available below. Install the shared SU-02 renderer locally for graph visualization.';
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
            if (source_revision === sourceRevision) inspect(kind, id);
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
      legacyControls(!workbench);
      el('graph-controls').hidden = false;
      status(`Empirical network ready: ${view.edges.length} of ${result.view.edges.length} measured associations supplied to the graph at ≥ ${threshold} bits. Matrix includes every attempted pair.${workbench ? '' : ' Basic shared viewer: update the local PAH_Shared package to enable the graph workbench.'}`);
    } catch (error) {
      status(`Shared graph rejected a view: ${error.message}`);
    }
  }
  function renderMatrix() {
    const report = result.report, table = el('matrix');
    const nodes = report.nodes, pairs = report.pairs;
    // Avoid an argument-count ceiling on the full pair population.
    let max = 0;
    for (const pair of pairs) {
      if (Number.isFinite(pair.value_bits)) max = Math.max(max, Math.abs(pair.value_bits));
    }
    const pairKey = (a, b) => JSON.stringify([a, b]);
    const byPair = new Map();
    for (const pair of pairs) {
      byPair.set(pairKey(pair.source_id, pair.target_id), pair);
      byPair.set(pairKey(pair.target_id, pair.source_id), pair);
    }
    const head = document.createElement('thead'), header = document.createElement('tr');
    const corner = document.createElement('th'); corner.scope = 'col';
    function setLabel(cell, name) {
      const label = document.createElement('span'); label.className = 'pah-matrix-label';
      label.textContent = name; cell.title = name; cell.append(label);
    }
    setLabel(corner, 'Variable / variable'); header.append(corner);
    for (const node of nodes) {
      const cell = document.createElement('th'); cell.scope = 'col';
      setLabel(cell, node.variable_id); header.append(cell);
    }
    head.append(header); table.append(head);
    const body = document.createElement('tbody');
    for (const a of nodes) {
      const row = document.createElement('tr');
      const label = document.createElement('th'); label.scope = 'row';
      setLabel(label, a.variable_id); row.append(label);
      for (const b of nodes) {
        const cell = document.createElement('td');
        const same = a.id === b.id;
        const pair = same ? null : byPair.get(pairKey(a.id, b.id));
        const value = same ? a.entropy_bits : pair?.value_bits;
        const id = same ? a.id : pair?.id;
        const kind = same ? 'node' : 'edge';
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'mlwb-network-matrix-cell pah-matrix-value';
        const measured = Number.isFinite(value);
        button.textContent = measured ? Number(value).toFixed(3) : '—';
        button.title = same ? `${a.variable_id}: H(X) · n=${a.support}`
          : `${a.variable_id} ↔ ${b.variable_id} · n=${pair?.support ?? 0} · ${pair?.status ?? 'unavailable'}`;
        button.addEventListener('click', () => {
          inspect(kind, id);
          if (viewer && (same || result.view.edges.some(e => e.id === id))) {
            const visible = same || displayedView?.edges.some(e => e.id === id);
            if (visible) viewer.select(kind, id, {recenter:true});
          }
        });
        cell.dataset.matrixState = !measured ? 'unavailable' : same ? 'diagonal' : 'measured';
        cell.dataset.matrixPalette = 'blue';
        cell.dataset.strength = String(measured && !same && max > 0
          ? Math.min(4, Math.ceil(4 * Math.abs(value) / max)) : 0);
        cell.append(button); row.append(cell);
      }
      body.append(row);
    }
    table.append(body);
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
                 'X-ML-Lab-Network':'explicit-analysis'},
        body:JSON.stringify(payload),
      });
      const data = await response.json();
      if (token !== epoch) return;
      if (!response.ok) throw new Error(data.error || `Network analysis failed (${response.status})`);
      if (data.source_revision !== sourceRevision || data.view.source_revision !== sourceRevision)
        throw new Error('Source changed while computing the network; reopen the file.');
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
      renderMatrix();
      action('export').disabled = false;
      status('Information matrix ready. Every attempted pair is preserved.');
      if (!association || association.open) await openAssociation();
    } catch (error) { if (token === epoch) { reset(); status(`Network unavailable: ${error.message}`); } }
    finally { busy = false; action('compute').disabled = false; }
  }
  // The source hierarchy is the primary graph. Mount the optional association
  // view only when explicitly opened (or a saved open preference is restored).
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
    else workbench?.restore(); // Keep the graph in its owner panel when collapsed.
  });
  for (const name of ['variables','conditioning','bins','missing','min-samples','min-stratum']) el(name)?.addEventListener('change',()=>{
    epoch++; reset(); status('Settings changed. Compute explicitly.');
  });
  action('compute').addEventListener('click', compute);
  el('threshold').addEventListener('change', renderGraph);
  action('fit').addEventListener('click', () => viewer?.fit());
  action('overview').addEventListener('click', () => viewer?.overview());
  action('clear').addEventListener('click', () => {
    el('inspector').textContent = 'Select a graph node, link or matrix cell.';
    if (viewer && displayedView) viewer.update(displayedView, {preserveSelection:false});
  });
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
