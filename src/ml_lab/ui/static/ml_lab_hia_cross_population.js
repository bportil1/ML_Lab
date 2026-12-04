/* WCS-14: explicit relational scopes; no client-side pairing or estimation. */
(() => {
  'use strict';
  const root = document.querySelector('[data-cross-population]');
  if (!root) return;
  const $ = n => root.querySelector(`[data-cross-${n}]`);
  const catalog = JSON.parse($('catalog').textContent);
  const byId = new Map(catalog.map(p => [p.id,p]));
  const status = s => { $('status').textContent = s; };
  let epoch = 0, saved = null;
  const invalidate = () => {
    epoch++; saved = null; $('results').hidden = true; $('summary').replaceChildren();
    $('report').textContent = ''; $('export').disabled = true; $('compute').disabled = false;
    status('Settings changed. Compute explicitly.');
  };
  const ancestry = id => {
    const out = [];
    while (byId.has(id)) { out.unshift(id); id = byId.get(id).parent; }
    return out;
  };
  function options(select, entries) {
    const previous = new Set([...select.selectedOptions].map(o => o.value));
    select.replaceChildren();
    for (const [value,label] of entries) {
      const option = document.createElement('option'); option.value = value; option.textContent = label;
      option.selected = previous.has(value); select.append(option);
    }
  }
  const populationOptions = ids => ids.map(id => [id, `${id} (${byId.get(id).records} occurrences)`]);
  const variableOptions = ids => ids.flatMap(id => byId.get(id).bindings
    .filter(b => !b.merged_sources && b.node_ids.length === 1)
    .map(b => [JSON.stringify({population_id:id,variable_id:b.variable_id}), `${id} — ${b.variable_id} [${b.node_ids[0]}]`]));
  function refresh(descendants = false) {
    const a = $('ancestor').value;
    if (descendants) options($('descendant'), populationOptions(catalog.filter(p => p.id !== a && ancestry(p.id).includes(a)).map(p => p.id)));
    const d = $('descendant').value, mode = $('mode').value;
    const path = ancestry(d).slice(ancestry(d).indexOf(a));
    const occurrence = mode === 'occurrence';
    $('weighting').disabled = occurrence;
    if (occurrence) $('weighting').value = 'ancestor_equal';
    options($('left'), variableOptions(mode === 'descendant_dependence' ? [d] : [a]));
    options($('right'), occurrence ? [] : variableOptions([d]));
    options($('conditioning'), occurrence ? [] : variableOptions(path));
    $('right').disabled = occurrence; $('conditioning').disabled = occurrence;
    $('description').textContent = occurrence
      ? 'One count per observed ancestor only when all links establish complete coverage. Verified zero is included; unknown is excluded. Select ancestor variables to condition count and presence.'
      : 'Value estimates use complete eligible linked descendants only. Zero-child ancestors do not contribute value rows. Equal-ancestor weighting divides each represented ancestor’s mass among its eligible descendants. Incomplete coverage limits conclusions to observed records. Floating-point values require explicit discretization outside this inspector.';
  }
  options($('ancestor'), populationOptions(catalog.filter(p => catalog.some(c => c.parent === p.id)).map(p => p.id)));
  refresh(true);
  $('ancestor').addEventListener('change', () => { refresh(true); invalidate(); });
  for (const name of ['descendant','mode']) $(name).addEventListener('change', () => { refresh(); invalidate(); });
  for (const name of ['weighting','left','right','conditioning','min']) $(name).addEventListener('change', invalidate);
  $('min').addEventListener('input', invalidate);
  const graph = root.closest('[data-mlwb-shared-graph]');
  graph?.addEventListener('mlwb:source-reset', invalidate);
  const chosen = name => [...$(name).selectedOptions].map(o => JSON.parse(o.value));
  const show = (parent, title, entries) => {
    const heading = document.createElement('h4'); heading.textContent = title; parent.append(heading);
    const table = document.createElement('table'), body = table.createTBody();
    for (const [key,value] of entries) {
      const row = body.insertRow(), th = document.createElement('th'); th.scope='row'; th.textContent=key; row.append(th);
      row.insertCell().textContent = value == null ? 'Unavailable' : typeof value === 'number' ? String(Number(value.toPrecision(10))) : String(value);
    }
    const wrap = document.createElement('div'); wrap.className='table-wrap'; wrap.append(table); parent.append(wrap);
  };
  $('compute').addEventListener('click', async () => {
    const min = Number($('min').value);
    if (!Number.isSafeInteger(min) || min < 2) { status('Minimum support must be an integer of at least two.'); return; }
    const config = {source_revision:root.dataset.revision,dataset_digest:root.dataset.digest,
      ancestor:$('ancestor').value,descendant:$('descendant').value,mode:$('mode').value,
      weighting:$('weighting').value,left:chosen('left'),right:chosen('right'),conditioning:chosen('conditioning'),min_samples:min};
    invalidate(); const token=epoch; $('compute').disabled=true; status('Computing explicit linked information…');
    try {
      const response = await fetch(root.dataset.url,{method:'POST',credentials:'same-origin',cache:'no-store',
        headers:{'Content-Type':'application/json','Accept':'application/json','X-ML-Lab-HIA':'explicit-cross-population'},body:JSON.stringify(config)});
      const data = await response.json();
      if (token !== epoch) return;
      if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
      const report = data.report;
      // Compare the returned configuration without relying on JSON object key order.
      const canonical = x => Array.isArray(x) ? x.map(canonical) : x && typeof x === 'object' ? Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])) : x;
      if (data.source_revision !== config.source_revision || report.dataset_digest !== config.dataset_digest ||
          JSON.stringify(canonical(data.configuration)) !== JSON.stringify(canonical(config))) throw new Error('Report does not match the current scope.');
      const summary=$('summary');
      show(summary,'Cohort and coverage',Object.entries(report.support).filter(([k,v])=>typeof v==='number').map(([k,v])=>[k.replaceAll('_',' '),v]));
      show(summary,'Estimator',[['Weighting',report.weighting_definition],['Cohort',report.cohort_policy],['Path',report.ancestry_path.join(' → ')],['Units',report.units]]);
      for (const [key,label] of [['information','Linked value information'],['count_distribution','Occurrence count'],['presence_distribution','Presence'],['conditional_count_information','Count conditioned on ancestor variables'],['conditional_presence_information','Presence conditioned on ancestor variables']]) {
        if (!report[key]) continue;
        const block=report[key];
        show(summary,label,Object.entries(block).filter(([k,v])=>k==='status'||k.endsWith('_bits')||typeof v==='number').map(([k,v])=>[k.replaceAll('_',' '),v]));
        if (block.support && typeof block.support==='object') show(summary,'Estimate support',Object.entries(block.support));
        if (block.frequencies) show(summary,'Frequency distribution',block.frequencies.map(r=>[String(r.value),r.count]));
      }
      $('report').textContent=JSON.stringify(data,null,2); $('results').hidden=false;
      saved=data; $('export').disabled=false; status('Report completed. Unavailable estimates are not zero.');
    } catch (error) { if(token===epoch) status('Linked analysis unavailable: '+error.message); }
    finally { if(token===epoch) $('compute').disabled=false; }
  });
  $('export').addEventListener('click', () => {
    if (!saved) return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(saved,null,2)],{type:'application/json'}));
    const link=document.createElement('a'); link.href=url; link.download='ml-lab-linked-information.json';
    document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),5000);
  });
})();
