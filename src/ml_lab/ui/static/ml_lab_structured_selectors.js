/* WCS-15: full, searchable source-scoped selectors. Native option values are
 * exact IDs; the search only changes visibility, never the analysis cohort.
 * Explicit advanced mapping remains possible for sources without a verified map.
 */
(() => {
  'use strict';
  const enhanced = new WeakSet();
  const button = (label, fn) => {
    const b = document.createElement('button'); b.type = 'button';
    b.className = 'button mini secondary'; b.textContent = label;
    b.addEventListener('click', fn); return b;
  };
  const changed = el => el.dispatchEvent(new Event('change', {bubbles:true}));
  const selected = el => Array.from(el.selectedOptions || [], opt => opt.value);
  function fill(el, items, blank = 'Choose…', keep = true) {
    if (!el || el.tagName !== 'SELECT') return;
    const old = new Set(keep ? selected(el) : []);
    const options = document.createDocumentFragment();
    if (!el.multiple) options.append(new Option(blank, ''));
    for (const item of items) {
      const id = typeof item === 'string' ? item : item.id;
      const label = typeof item === 'string' ? item : item.label;
      const option = new Option(label, id, false, old.has(id));
      option.title = id; options.append(option);
    }
    el.replaceChildren(options);
    if (!el.multiple && !old.has(el.value)) el.value = '';
  }
  function enhance(el) {
    if (!el || enhanced.has(el)) return;
    enhanced.add(el);
    const label = el.closest('label');
    const name = label ? Array.from(label.childNodes).filter(x=>x.nodeType===3).map(x=>x.textContent).join(' ').trim() : 'available identifiers';
    const tools = document.createElement('div'); tools.className = 'mlwb-wcs15-selector-tools';
    const search = document.createElement('input'); search.type = 'search';
    search.placeholder = 'Search choices'; search.setAttribute('aria-label', `Search ${name || 'choices'}`);
    const info = document.createElement('span'); info.className = 'tiny muted'; info.setAttribute('role','status');
    const ordered = document.createElement('ol'); ordered.className = 'mlwb-wcs15-order';
    function refresh() {
      const term = search.value.toLocaleLowerCase();
      let visible = 0, count = 0;
      for (const opt of el.options) {
        if (opt.value === '') continue;
        const match = !term || `${opt.textContent} ${opt.value}`.toLocaleLowerCase().includes(term);
        // Never conceal a selected item: a search must not hide active choices.
        opt.hidden = !match && !opt.selected;
        if (match && !opt.disabled) visible++;
        count++;
      }
      search.disabled=el.disabled;
      for(const b of tools.querySelectorAll(':scope > button')) b.disabled=el.disabled;
      info.textContent = `${visible}/${count} matching · ${selected(el).filter(Boolean).length} selected`;
      if (el.hasAttribute('data-wcs15-ordered')) {
        ordered.replaceChildren();
        const opts = Array.from(el.selectedOptions);
        opts.forEach((opt, i) => {
          const li = document.createElement('li'), text = document.createElement('span');
          text.textContent = opt.textContent; text.title = opt.value;
          const up = button('Up', () => { el.insertBefore(opt, opts[i-1]); changed(el); });
          const down = button('Down', () => { el.insertBefore(opts[i+1], opt); changed(el); });
          up.disabled = i === 0; down.disabled = i === opts.length-1;
          li.append(text,up,down); ordered.append(li);
        });
      }
    }
    tools.append(search, info);
    if (el.multiple) {
      tools.append(button('Select matching', () => {
        const term = search.value.toLocaleLowerCase();
        for (const opt of el.options) if (!opt.disabled && opt.value && `${opt.textContent} ${opt.value}`.toLocaleLowerCase().includes(term)) opt.selected = true;
        changed(el);
      }), button('Clear selection', () => { for (const opt of el.options) opt.selected = false; changed(el); }));
    }
    if (el.hasAttribute('data-wcs15-ordered')) tools.append(ordered);
    // Keep the label associated solely with its select. Search and action
    // buttons are siblings of the label, not nested interactive controls.
    if (label) {
      const wrap = document.createElement('div'); wrap.className = 'mlwb-wcs15-picker';
      label.before(wrap); wrap.append(label, tools);
    } else el.after(tools);
    search.addEventListener('keydown', event=>{if(event.key==='Enter') event.preventDefault();});
    search.addEventListener('input', refresh); el.addEventListener('change', refresh);
    new MutationObserver(refresh).observe(el, {childList:true, subtree:true, attributes:true, attributeFilter:['disabled']}); refresh();
  }
  document.querySelectorAll('select[data-wcs15-picker]').forEach(enhance);
  const root = document.querySelector('[data-mlwb-shared-graph]');
  let graph = null, nodeId = null, scope = null;
  let nodes = [], mapped = new Map(), declared = false, columns = [], labelCounts=new Map();
  const field = name => root?.querySelector(`[data-${name}]`);
  const opts = id => !id ? [] : declared ? mapped.get(id) || [] : columns;
  const hasBinding = n => !declared || mapped.has(n.id);
  function nodeItems(predicate = () => true) {
    return nodes.filter(n=>hasBinding(n) && predicate(n)).map(n=>{
      const name=n.label || n.id, bindings=mapped.get(n.id)||[];
      const detail=bindings.length ? bindings.join(' · ') : labelCounts.get(name)>1 ? n.id : '';
      return {id:n.id,label:detail && detail!==name ? `${name} — ${detail}` : name};
    });
  }
  const levelOf = n => /^depth-\d+$/.test(n.group || '') ? Number(n.group.slice(6)) : null;
  const pickColumn = (name, id, blank='Choose observed column…') => {
    const el = field(name); if (!el) return;
    const available = opts(id); fill(el, available, blank);
    if (id && declared && available.length === 1) el.value = available[0];
  };
  function roleNodes() {
    if (scope?.scope?.kind !== 'level') return [];
    const role = field('hia-conditional-role')?.value;
    const members = new Set(scope.node_ids);
    const depth = scope.scope.level;
    return nodeItems(n => role==='level' ? members.has(n.id) : role==='prior' ? levelOf(n)!==null && levelOf(n)<depth : !members.has(n.id));
  }
  function refreshScope() {
    const kind = scope?.scope?.kind;
    const members = new Set(scope?.node_ids || []);
    fill(field('hia-branch-node'), kind==='branch'?nodeItems(n=>members.has(n.id)):[]);
    fill(field('hia-branch-context-node'), kind==='branch'?nodeItems(n=>!members.has(n.id)):[], 'No context');
    fill(field('hia-level-node'), kind==='level'?nodeItems(n=>members.has(n.id)):[]);
    fill(field('hia-conditional-node'), roleNodes());
    for (const [n,c] of [['hia-branch-node','hia-branch-column'],['hia-branch-context-node','hia-branch-context-column'],['hia-level-node','hia-level-column'],['hia-conditional-node','hia-conditional-column']]) pickColumn(c,field(n)?.value);
    for (const b of root?.querySelectorAll('[data-wcs15-add]') || []) {
      const name=b.dataset.wcs15Add;
      const selector=field(`hia-${name}-node`);
      b.disabled=!declared || !selector || !Array.from(selector.options).some(o=>o.value && opts(o.value).length===1) || (name==='conditional' && field('hia-conditional-role')?.value==='target');
    }
  }
  function refreshSelectedNode() {
    // Keep the existing exact atomic controller and neighbor scope; populate
    // only eligible columns for explicitly verified sources.
    const adjacent = new Set();
    for (const edge of graph?.view?.edges || []) {
      if (edge.source===nodeId) adjacent.add(edge.target);
      if (edge.target===nodeId) adjacent.add(edge.source);
    }
    fill(field('hia-neighbor-choice'), nodeItems(n=>adjacent.has(n.id)), 'Choose adjacent node…');
    fill(field('hia-neighbor-given-node'), nodeItems(n=>n.id!==nodeId),'No conditioning',false);
    pickColumn('hia-neighbor-center-column',nodeId);
    pickColumn('hia-neighbor-column',field('hia-neighbor-choice')?.value);
    pickColumn('hia-neighbor-given-column',field('hia-neighbor-given-node')?.value,'No conditioning');
    pickColumn('su10-column',nodeId);
    const center=field('hia-neighbor-center-column'); if(center) changed(center);
  }
  if (root) {
    const sandboxFields=['groups','targets','info-target','retained','predictors','study-target','variance','reconstruction','holdout-group'];
    root.addEventListener('mlwb:source-reset', () => {
      graph=null; nodeId=null; scope=null; nodes=[]; mapped=new Map(); declared=false; columns=[];
      for(const n of ['hia-network-node','hia-neighbor-choice','hia-neighbor-given-node','hia-network-column','su10-column']) fill(field(n),[], 'Choose…',false);
      for (const name of sandboxFields) fill(field('su10-'+name),[], 'None',false);
      refreshScope();
    });
    root.addEventListener('mlwb:source-open', event => {
      graph=event.detail?.payload; nodeId=null; scope=null; nodes=graph?.view?.nodes || [];
      columns=graph?.binding_contract?.observed_columns || [];
      labelCounts=new Map();
      for(const n of nodes) {const name=n.label||n.id;labelCounts.set(name,(labelCounts.get(name)||0)+1);}
      const bindings=graph?.binding_contract?.verified_mappings;
      declared=Array.isArray(bindings); mapped=new Map();
      for (const m of bindings || []) {
        if (!mapped.has(m.node_id)) mapped.set(m.node_id,[]);
        mapped.get(m.node_id).push(m.variable_id);
      }
      fill(field('hia-network-node'),nodeItems());
      pickColumn('hia-network-column',field('hia-network-node')?.value);
      for (const name of sandboxFields) fill(field('su10-'+name),columns,'None',false);
      refreshScope(); refreshSelectedNode();
    });
    root.addEventListener('mlwb:hia-scope', event => {
      const detail=event.detail;
      if (!graph || detail?.source_revision!==graph.view.source_revision || detail.source_digest!==graph.binding_contract?.source_digest) return;
      scope=detail.selection;
      refreshScope(); pickColumn('hia-network-column',field('hia-network-node')?.value);
    });
    root.addEventListener('mlwb:graph-select', event => {
      if (!graph || event.detail?.source_revision!==graph.view.source_revision) return;
      nodeId=event.detail.kind==='node'?event.detail.id:null;
      refreshSelectedNode();
    });
    const pairs=[['hia-branch-node','hia-branch-column'],['hia-branch-context-node','hia-branch-context-column'],['hia-level-node','hia-level-column'],['hia-network-node','hia-network-column'],['hia-conditional-node','hia-conditional-column'],['hia-neighbor-choice','hia-neighbor-column'],['hia-neighbor-given-node','hia-neighbor-given-column']];
    for(const [n,c] of pairs) field(n)?.addEventListener('change',()=>{
      pickColumn(c,field(n).value,c.includes('given')||c.includes('context')?'None':'Choose observed column…');
      if(field(c)) changed(field(c));
    });
    field('hia-conditional-role')?.addEventListener('change',refreshScope);
    root.addEventListener('click', event=>{
      if(event.target.closest('[data-hia-member]')) {
        for(const [n,c] of pairs) pickColumn(c,field(n)?.value);
      }
    });
    // Explicit bulk event: controllers validate the scope and update their
    // mapping arrays once, avoiding quadratic DOM rebuilds.
    for(const b of root.querySelectorAll('[data-wcs15-add]')) b.addEventListener('click',()=>{
      const name=b.dataset.wcs15Add, picker=field(`hia-${name}-node`), col=field(`hia-${name}-column`);
      if(!declared || !picker || !col || (name==='conditional' && field('hia-conditional-role')?.value==='target')) return;
      const mappings=Array.from(picker.options,o=>o.value).filter(id=>id && opts(id).length===1).map(id=>({node_id:id,variable_id:opts(id)[0]}));
      root.dispatchEvent(new CustomEvent('mlwb:wcs15-add-mappings',{detail:{scope:name,mappings}}));
      picker.value=''; pickColumn(`hia-${name}-column`,'');
    });
    // Explicit factor parent sets: choices from the actual conditional mappings.
    const factor=field('wcs15-factor-parents'), raw=field('hia-factorization-parents'), mode=field('hia-factorization-mode');
    let conditional=null;
    function factorChoices() {
      if(!factor || !raw || !mode) return;
      factor.replaceChildren(); factor.hidden=mode.value!=='explicit_prior_parent_sets' || !conditional;
      if(factor.hidden) return;
      let old={}; try { old=JSON.parse(raw.value); } catch (_) { /* invalid advanced JSON retained until explicit edit */ }
      const editors=[];
      for(const m of conditional.mappings || []) {
        const label=document.createElement('label'); label.textContent=`Prior parents for ${m.variable_id}`;
        const sel=document.createElement('select'); sel.multiple=true; sel.size=4;
        const prior=conditional.preceding_mappings || [];
        for(const p of prior) sel.append(new Option(p.variable_id,p.node_id,false,Array.isArray(old?.[m.node_id])&&old[m.node_id].includes(p.node_id)));
        label.append(sel); factor.append(label); editors.push([m.node_id,sel]); enhance(sel);
        sel.addEventListener('change',()=>{raw.dataset.wcs15Pending='1'; changed(raw);});
      }
      const commit=button('Use selected parent sets',()=>{
        raw.value=JSON.stringify(Object.fromEntries(editors.map(([id,el])=>[id,selected(el)]))); delete raw.dataset.wcs15Pending; changed(raw);
      }); factor.append(commit);
    }
    root.addEventListener('mlwb:source-reset',()=>{conditional=null;factorChoices();});
    root.addEventListener('mlwb:hia-conditional-mappings',e=>{conditional=e.detail;if(raw) raw.dataset.wcs15Pending='1';factorChoices();});
    raw?.addEventListener('input',()=>{delete raw.dataset.wcs15Pending;factorChoices();});
    mode?.addEventListener('change',()=>{
      if(raw){if(mode.value==='shared_joint_prior'){raw.value='{}';delete raw.dataset.wcs15Pending;}else raw.dataset.wcs15Pending='1';changed(raw);}
      factorChoices();
    });
  }
  // Guided discretization uses the existing JSON wire format. Numeric typing
  // remains an estimator decision, not a name-based guess by the UI.
  const catalog = document.querySelector('[data-wcs15-variables]');
  let variables=[];
  try { if(catalog) variables=JSON.parse(catalog.textContent); } catch (_) {}
  function jsonEditor(raw, title, choices, valuesFor, parse, serialize) {
    const label=raw.closest('label'); if(!label) return;
    const panel=document.createElement('fieldset'); panel.className='mlwb-wcs15-json-editor';
    const legend=document.createElement('legend'); legend.textContent=title;
    const varLabel=document.createElement('label'); varLabel.textContent='Variable';
    const picker=document.createElement('select'); varLabel.append(picker);
    const controls=document.createElement('div'); controls.className='mlwb-wcs15-json-controls';
    const status=document.createElement('p'); status.className='tiny muted'; status.setAttribute('role','status');
    const entries=document.createElement('ul'); entries.className='mlwb-wcs15-order';
    let valueControls=null;
    function updateValues() {controls.replaceChildren();valueControls=valuesFor(picker.value,controls);}
    function read() { return parse(JSON.parse(raw.value || serialize(new Map()))); }
    function write(data) {raw.value=serialize(data); changed(raw);}
    function draw() {
      entries.replaceChildren();
      let data; try {data=read();} catch(e) {status.textContent='Invalid advanced JSON; correct it before using guided selections.';return;}
      status.textContent=`${data.size} explicitly configured`;
      for(const [key,value] of data) {
        const li=document.createElement('li'), text=document.createElement('span');
        text.textContent=`${key}: ${JSON.stringify(value)}`;
        li.append(text,button('Remove',()=>{const d=read();d.delete(key);write(d);}));entries.append(li);
      }
    }
    const add=button('Add / update selected variable',()=>{
      if(!picker.value || !valueControls) {status.textContent='Select an available variable first.';return;}
      try {const d=read();d.set(picker.value,valueControls());write(d);} catch(e) {status.textContent=e.message;}
    });
    panel.append(legend,varLabel,controls,add,status,entries);
    label.before(panel);
    const advanced=document.createElement('details'), summary=document.createElement('summary');summary.textContent='Advanced JSON (optional)';
    label.before(advanced);advanced.append(summary,label);
    enhance(picker); picker.addEventListener('change',updateValues);
    raw.addEventListener('change',draw);raw.addEventListener('input',draw);
    const refresh=()=>{fill(picker,choices());updateValues();draw();}; refresh();
    return refresh;
  }
  const binFields=document.querySelectorAll('textarea[data-hia-neighbor-bins], textarea[data-hia-branch-bins], textarea[data-hia-level-bins], textarea[data-hia-network-bins], textarea[data-hia-conditional-bins], textarea[data-su10-bins], textarea[data-network-bins], textarea[name="bins"]');
  for(const raw of binFields) {
    const listForm=raw.hasAttribute('data-su10-bins');
    const refresh=jsonEditor(raw,'Explicit numeric discretization',()=>variables,(_id,holder)=>{
      const mode=document.createElement('select');mode.append(new Option('Quantile','quantile'),new Option('Equal width','equal_width'));
      const count=document.createElement('input');count.type='number';count.min='2';count.max='128';count.step='1';count.value='4';
      for(const [text,el] of [['Method',mode],['Bins',count]]) {const label=document.createElement('label');label.textContent=text;label.append(el);holder.append(label);}
      return ()=>{const n=Number(count.value);if(!Number.isInteger(n)||n<2||n>128) throw new Error('Bin count must be an integer from 2 through 128.');return {mode:mode.value,bins:n};};
    },obj=>{
      if(listForm) {
        if(!Array.isArray(obj)||obj.some(x=>!Array.isArray(x)||x.length!==3)||new Set(obj.map(x=>x[0])).size!==obj.length) throw new Error('Expected bin list');
        return new Map(obj.map(([id,mode,bins])=>[id,{mode,bins}]));
      }
      if(!obj||typeof obj!=='object'||Array.isArray(obj)) throw new Error('Expected bin mapping');
      return new Map(Object.entries(obj));
    },data=>JSON.stringify(listForm?Array.from(data,([id,value])=>[id,value.mode,value.bins]):Object.fromEntries(data)));
    if(root?.contains(raw)) root.addEventListener('mlwb:source-reset',()=>{raw.value=listForm?'[]':'{}';changed(raw);refresh?.();});
  }
  // Model query IDs belong to the explicit model, not necessarily the source
  // columns. Refresh from the draft without executing or validating a model.
  for(const query of document.querySelectorAll('[data-wcs15-model-query]')) {
    const model=query.form?.querySelector('[name="model_json"]');
    if(!model) continue;
    function update() {
      let ids=[];
      try {const v=JSON.parse(model.value)?.variables; if(Array.isArray(v)) ids=[...new Set(v.map(x=>x?.id).filter(x=>typeof x==='string'&&x))];} catch (_) {}
      fill(query,ids);
    }
    model.addEventListener('input',update); update();
    const evidence=query.form.querySelector('[name="evidence"]');
    if(evidence) {
      const modelVars=()=>{try {const v=JSON.parse(model.value)?.variables;return Array.isArray(v)?v.filter(x=>typeof x?.id==='string'&&x.id):[];} catch(_) {return [];}};
      const refresh=jsonEditor(evidence,'Evidence',()=>modelVars().map(v=>v.id),(id,holder)=>{
        const sel=document.createElement('select'),label=document.createElement('label');label.textContent='Observed state';
        const states=modelVars().find(v=>v.id===id)?.states;
        for(const value of Array.isArray(states)?states:[]) if(typeof value==='string') sel.append(new Option(value===''?'(empty string)':value,value));
        label.append(sel);holder.append(label);
        return ()=>{if(sel.selectedIndex<0) throw new Error('Choose a declared state.');return sel.value;};
      },obj=>{if(!obj||typeof obj!=='object'||Array.isArray(obj)||Object.values(obj).some(x=>typeof x!=='string')) throw new Error('Expected evidence mapping');return new Map(Object.entries(obj));},data=>JSON.stringify(Object.fromEntries(data)));
      model.addEventListener('input',()=>refresh?.());
    }
  }
  // Export the exact already-computed report, without executing its form again.
  for (const button of document.querySelectorAll('[data-structured-report-download]')) {
    button.addEventListener('click', () => {
      const report = button.closest('section')?.querySelector('[data-structured-report-json]');
      if (!report) return;
      const url = URL.createObjectURL(new Blob([report.textContent], {type:'application/json'}));
      const link = document.createElement('a'); link.href = url;
      link.download = 'structured-analysis.json'; link.click(); URL.revokeObjectURL(url);
    });
  }
})();
