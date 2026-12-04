/* WCS-13: explicit graph-driven, server-resolved single-population statistics. */
(() => {
  'use strict';
  const root = document.querySelector('[data-mlwb-shared-graph]');
  const panel = root?.querySelector('[data-hia-context]');
  if (!panel) return;
  const $ = name => panel.querySelector(`[data-hia-context-${name}]`);
  const buttons = [...panel.querySelectorAll('[data-hia-context-scope]')];
  const say = message => { $('status').textContent = message; };
  let graph = null, selected = null, epoch = 0, saved = null;
  const enabled = () => {
    for (const button of buttons) button.disabled = !graph || !selected;
  };
  const clear = () => {
    epoch++; saved = null;
    $('results').hidden = true; $('summary').replaceChildren(); $('tables').replaceChildren();
    $('report').textContent = ''; $('export').disabled = true;
    enabled();
  };
  root.addEventListener('mlwb:source-reset', () => {
    graph = null; selected = null; clear(); panel.hidden = true;
  });
  root.addEventListener('mlwb:source-open', event => {
    graph = event.detail?.payload || null; selected = null; clear(); panel.hidden = !graph;
    $('selection').textContent = 'Select an original source node to inspect its population-specific statistics.';
    say('No statistics computed.');
  });
  root.addEventListener('mlwb:graph-select', event => {
    const detail = event.detail;
    if (!graph || detail?.source_revision !== graph.view.source_revision) return;
    const id = detail.kind === 'node' && Object.hasOwn(graph.inspector?.nodes || {}, detail.id) ? detail.id : null;
    if (id === selected) return;
    selected = id; clear();
    const record = id ? graph.inspector.nodes[id] : null;
    const info = id && Object.hasOwn(graph.hierarchy_context?.nodes || {}, id) ? graph.hierarchy_context.nodes[id] : null;
    $('selection').textContent = record ? `${record.label || id} (${id}) · level ${info?.level ?? 'not applicable'} · population ${graph.population_context?.selected ?? 'current source'} · ${info?.eligible_variables?.length ?? 0} eligible direct bindings` : 'Select an original source node, not an edge or display summary.';
    say('No statistics computed for this selection.');
  });
  $('min').addEventListener('input', () => { clear(); say('Settings changed. Compute again.'); });
  const display = value => value == null ? 'Unavailable' : typeof value === 'number' ? String(Number(value.toPrecision(8))) : String(value);
  const metric = (container, name, value) => {
    const div = document.createElement('div'), span = document.createElement('span'), strong = document.createElement('strong');
    span.textContent = name; strong.textContent = display(value); div.append(span, strong); container.append(div);
  };
  function table(title, headings, rows) {
    if (!rows.length) return;
    const heading = document.createElement('h4'); heading.textContent = title;
    const wrap = document.createElement('div'); wrap.className = 'mlwb-hia-neighbor-results-scroll';
    const element = document.createElement('table'); element.className = 'mlwb-hia-neighbor-table'; element.setAttribute('aria-label', title);
    const tr = element.createTHead().insertRow();
    for (const name of headings) { const th = document.createElement('th'); th.scope = 'col'; th.textContent = name; tr.append(th); }
    const body = element.createTBody();
    for (const row of rows) { const r = body.insertRow(); for (const v of row) r.insertCell().textContent = display(v); }
    wrap.append(element); $('tables').append(heading, wrap);
  }
  function render(data) {
    const c = data.context, r = data.report;
    const metrics = document.createElement('div'); metrics.className = 'mlwb-hia-atomic-metrics';
    metric(metrics, 'Population', c.population_id ?? 'Current source');
    metric(metrics, 'Observation unit', c.observation_unit);
    metric(metrics, 'Structural level', c.level);
    if (c.population_records != null) metric(metrics, 'Recorded population occurrences', c.population_records);
    if (c.population_coverage != null) metric(metrics, 'Default population coverage', c.population_coverage);
    metric(metrics, 'Aligned value rows', c.aligned_rows);
    metric(metrics, 'Structural nodes in scope', c.scope_node_ids.length);
    metric(metrics, 'Distinct mapped nodes in scope', new Set(c.mappings.map(m=>m.node_id)).size);
    metric(metrics, 'Nodes without eligible binding in scope', c.unmapped_node_ids.length);
    if (!c.mapping_declared) metric(metrics, 'Binding evidence', 'Not declared');
    if (c.scope === 'conditional_level') {
      metric(metrics, 'Mapped earlier-level nodes', new Set(c.preceding_mappings.map(m=>m.node_id)).size);
      metric(metrics, 'Earlier structural nodes', c.preceding_node_ids.length);
    }
    if (r) {
      if (c.scope === 'atomic') {
        metric(metrics, 'Observed scalar rows', r.support.observed_scalar_rows);
        metric(metrics, 'Unavailable / repeated rows', r.support.unavailable_rows);
        metric(metrics, 'Entropy (bits)', r.entropy.bits);
        metric(metrics, 'Entropy status', r.entropy.status);
        metric(metrics, 'Numeric mean', r.numeric.statistics?.mean);
        metric(metrics, 'Sample variance', r.numeric.statistics?.sample_variance);
        metric(metrics, 'Numeric status', r.numeric.status);
        table('Observed scalar distribution', ['Type','Value','Count'], r.scalar_distribution.map(x=>[x.type,x.value,x.count]));
        table('Value status counts (not branch occurrence counts)', ['Status','Rows'], Object.entries(r.status_counts));
        table('Recorded missing reasons', ['Reason','Rows'], Object.entries(r.missing_reason_counts));
      } else if (c.scope === 'neighbors') {
        table('Direct observed neighbors', ['Original node','Column','MI (bits)','MI support','MI status','Pearson','Spearman','Numeric support','Correlation status'], r.relationships.map(x=>[x.node_id,x.variable_id,x.mutual_information.mi_bits,x.mutual_information.support,x.mutual_information.status,x.correlations.pearson,x.correlations.spearman,x.correlations.support,x.correlations.status]));
      } else {
        const info = r.branch_information || r.level_information || r.level_conditioned_information || r.network_information;
        metric(metrics, 'Estimate status', info.status);
        metric(metrics, 'Complete-case support', info.support);
        metric(metrics, 'Excluded rows', info.excluded_rows);
        for (const [key,value] of Object.entries(info)) {
          if (key.endsWith('_bits')) metric(metrics,key.replaceAll('_',' '),value);
        }
        if (info.per_mapped_node) table('Mapped member information', ['Original node','Column','H(X) bits','H(X | other members) bits','MI with other members (bits)'], info.per_mapped_node.map(x=>[x.node_id,x.variable_id,x.entropy_bits,x.conditional_entropy_given_other_mapped_members_bits,x.mi_with_other_mapped_members_bits]));
        if (info.per_mapped_level_node) table('Conditioned member information', ['Column','H(X | prior) bits','H(X | others, prior) bits','MI with other members | prior (bits)'], info.per_mapped_level_node.map(x=>[x.variable_id,x.entropy_given_prior_bits,x.entropy_given_other_level_members_and_prior_bits,x.mi_with_other_level_members_given_prior_bits]));
        if (info.levels) table('Matched-cohort level information', ['Level','Mapped nodes','H(level) bits','H(level | earlier) bits','MI with earlier (bits)'], info.levels.map(x=>[x.level,x.mapped_node_count,x.level_joint_entropy_bits,x.incremental_joint_entropy_given_prior_bits,x.information_shared_with_prior_bits]));
        if (info.cross_level_pairs) table('Cross-level MI (not additive)', ['Level A','Level B','MI (bits)','Support'], info.cross_level_pairs.map(x=>[x.left_level,x.right_level,x.mutual_information_bits,x.support]));
      }
    } else {
      metric(metrics, 'Estimate availability', c.reason);
    }
    table('Resolved scope bindings', ['Original node','Observed column'], c.mappings.map(x=>[x.node_id,x.variable_id]));
    table('Earlier-level conditioning bindings', ['Original node','Observed column'], c.preceding_mappings.map(x=>[x.node_id,x.variable_id]));
    $('summary').replaceChildren(metrics);
    $('report').textContent = JSON.stringify(data,null,2);
    $('results').hidden = false; $('export').disabled = false;
  }
  for (const button of buttons) button.addEventListener('click', async () => {
    if (!graph || !selected) return;
    const min = Number($('min').value);
    if (!Number.isSafeInteger(min) || min < 2) { say('Minimum complete rows must be an integer of at least two.'); return; }
    const scope = button.dataset.hiaContextScope, node = selected, revision = graph.view.source_revision;
    clear(); const token = epoch;
    for (const b of buttons) b.disabled = true;
    say('Computing ' + scope.replaceAll('_',' ') + ' using verified current-population mappings…');
    try {
      const response = await fetch(root.dataset.hiaContextUrl, {
        method:'POST', credentials:'same-origin', cache:'no-store',
        headers:{'Content-Type':'application/json','Accept':'application/json','X-ML-Lab-HIA':'explicit-contextual-analysis',
          'X-ML-Lab-Publish':document.getElementById('hia-publish-analysis')?.checked ? 'explicit-analysis-publication' : ''},
        body:JSON.stringify({source_revision:revision,node_id:node,scope,min_samples:min}),
      });
      const data = await response.json();
      if (token !== epoch || !graph || selected !== node || graph.view.source_revision !== revision) return;
      if (!response.ok) throw new Error(data.error || `Analysis failed (${response.status})`);
      if (data.source_revision !== revision || data.context?.node_id !== node || data.context?.scope !== scope ||
          data.context?.source_digest !== graph.binding_contract?.source_digest ||
          (data.report && data.report.source_digest !== data.context.source_digest)) throw new Error('Response does not match selected source and scope.');
      render(data); saved = data;
      say(data.report ? 'Report completed. Unavailable estimates are not zero. Structural edges do not assert statistical dependence.' : data.context.reason);
      const publication = document.getElementById('hia-publication-status');
      if (publication && (data.publication || data.publication_error)) publication.textContent = data.publication_error ? 'Analysis computed, publication failed: ' + data.publication_error : 'Saved: ' + data.publication.descriptor.primary_path;
    } catch (error) { if (token === epoch) say('Contextual statistics unavailable: ' + error.message); }
    finally { if (token === epoch) enabled(); }
  });
  $('export').addEventListener('click', () => {
    if (!saved) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(saved,null,2)],{type:'application/json'}));
    const link = document.createElement('a'); link.href=url; link.download='ml-lab-contextual-hia.json';
    document.body.append(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(url),5000);
  });
})();
