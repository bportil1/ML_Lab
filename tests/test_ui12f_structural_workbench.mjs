// Controlled DOM with actual ML_Lab controllers and actual PAH_Shared renderer.
import test from 'node:test';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
const sharedURL=pathToFileURL(resolve(process.env.PAH_SHARED_GRAPH_MODULE || '../PAH_Shared/src/pah_shared/static/interactive_graph_view.mjs')).href;
const shared=await import(sharedURL);
assert.equal(typeof shared.mountInteractiveGraphWorkbench,'function');
const load=name=>readFile(new URL(`../src/ml_lab/ui/static/${name}`,import.meta.url),'utf8');
const sourceController=await load('ml_lab_structured_graph.js');
const sandboxController=await load('ml_lab_structured_sandbox.js');
class Element {
  constructor(name,doc){this.name=name;this.ownerDocument=doc;this.children=[];this.attrs={};this.dataset={};this.listeners={};this.style={};this.text='';this.value='';this.hidden=true;}
  appendChild(child){if(typeof child==='string')child=new Element('#text',this.ownerDocument),child.textContent=arguments[0];child.remove();this.children.push(child);child.parent=this;return child;}
  append(...children){children.forEach(child=>this.appendChild(child));}
  replaceChildren(...children){this.children.forEach(child=>child.parent=null);this.children=[];this.text='';this.append(...children);}
  remove(){if(this.parent){this.parent.children=this.parent.children.filter(x=>x!==this);this.parent=null;}}
  set textContent(value){this.replaceChildren();this.text=String(value);}
  get textContent(){return this.text;}
  setAttribute(k,v){this.attrs[k]=String(v);}
  getAttribute(k){return this.attrs[k]??null;}
  hasAttribute(k){return Object.hasOwn(this.attrs,k);}
  removeAttribute(k){delete this.attrs[k];}
  toggleAttribute(k,force){if(force)this.setAttribute(k,'');else this.removeAttribute(k);}
  addEventListener(k,fn){(this.listeners[k]??=[]).push(fn);}
  dispatchEvent(e){for(const fn of this.listeners[e.type]??[])fn(e);return true;}
  async fire(k){for(const fn of this.listeners[k]??[])await fn({target:this,preventDefault(){},stopPropagation(){}});}
  click(){return this.fire('click');}
  getBoundingClientRect(){return {left:0,top:0,width:1000,height:580};}
  setPointerCapture(){}
  querySelectorAll(s){return collect(this,x=>s==='title'?x.name==='title':s==='.pah-ig-node[data-node-id]'&&x.hasAttribute('data-node-id'));}
  querySelector(s){return this.querySelectorAll(s)[0]??null;}
}
function collect(root,predicate){return [...root.children].flatMap(c=>[...(predicate(c)?[c]:[]),...collect(c,predicate)]);}
const find=(root,predicate)=>collect(root,predicate)[0];
const revision='sha256:'+'a'.repeat(64), candidateRevision='sha256:'+'b'.repeat(64);
const view={schema:'pah-shared.graph-view@1',view_id:'original',source_revision:revision,graph_role:'source_structure',title:'Source',nodes:['a','b'].map(id=>({id,label:id,kind:'node',group:'layer'})),edges:[{id:'ab',source:'a',target:'b',directed:true,traceable:true}],display:{layout:'layers',coverage:{scope:'exhaustive',total_nodes:2,total_edges:1}},overlays:{nodes:{},edges:{}}};
const candidateView={...view,view_id:'candidate',source_revision:candidateRevision,title:'Candidate'};
const records=Object.fromEntries(view.nodes.map(n=>[n.id,{id:n.id,label:n.label,kind:n.kind}]));
const hierarchy=Object.fromEntries(view.nodes.map(n=>[n.id,{role:'active_observed',level:0,incoming:[],outgoing:[],anchors:['main'],eligible_variables:['x'],bindings:[]} ]));
const payload={view,inspector:{nodes:records,edges:{ab:{source_id:'a',target_id:'b',kind:'link'}}},hierarchy_context:{nodes:hierarchy},population_context:{selected:'main',populations:[{id:'main',records:8,coverage:'exhaustive'}]},binding_contract:{observed_columns:['x']}};
function fixture(url){
  const listeners=new Set(), winListeners=new Set(), win={location:{search:'',origin:'http://127.0.0.1'},addEventListener(k,fn){winListeners.add(fn);},removeEventListener(k,fn){winListeners.delete(fn);}};
  const doc={defaultView:win,fullscreenEnabled:false,createElement(name){return new Element(name,this);},createElementNS(ns,name){return this.createElement(name);},addEventListener(k,fn){listeners.add(fn);},removeEventListener(k,fn){listeners.delete(fn);}};
  const root=doc.createElement('section'), panel=doc.createElement('section'), g={},ga={},s={},sa={};
  for(const n of ['surface','status','inspector','rows','controls','row-search','row-count','context-controls','context-panel','node-context','population-actions','population-status','row-population'])g[n]=doc.createElement('div');
  for(const n of ['open','fit','zoom-in','zoom-out','overview','context','previous-page','next-page','export','close','previous-records','next-records'])ga[n]=Object.assign(doc.createElement('button'),{hidden:false});
  for(const n of ['status','selection','column','binding','bins','results','node-overlay','removed','preview-surface','preview','evidence','comparison','targets','groups','info-target','retained','information','operation','depth','observation-policy','compare'])s[n]=doc.createElement('div');
  for(const n of ['map','verified','inspect','preview','export'])sa[n]=doc.createElement('button');
  root.dataset={graphPayloadUrl:'/source',graphModuleUrl:url};panel.dataset.sandboxUrl='/sandbox';
  root.querySelector=q=>q==='[data-su10-sandbox]'?panel:q.includes('action=')?ga[q.match(/"([^"]+)"/)[1]]:g[q.slice(12,-1)];
  panel.querySelector=q=>q.includes('action=')?sa[q.match(/"([^"]+)"/)[1]]:s[q.slice(11,-1)];
  doc.querySelector=q=>q==='[data-mlwb-shared-graph]'?root:null;
  globalThis.document=doc;globalThis.window=win;globalThis.Option=function(label,value){const o=doc.createElement('option');o.textContent=label;o.value=value;return o;};
  globalThis.CustomEvent=class{constructor(type,{detail}={}){this.type=type;this.detail=detail;}};
  let sourceCalls=0,scienceCalls=0,live=null,events=[];
  root.addEventListener('mlwb:source-open',e=>live=e.detail.viewer);
  root.addEventListener('mlwb:graph-select',e=>events.push(e.detail));
  globalThis.fetch=async(path,options)=>{
    if(path==='/source'){sourceCalls++;return {ok:true,json:async()=>structuredClone(payload)};}
    scienceCalls++;assert.equal(path,'/sandbox');assert.equal(options.headers['X-ML-Lab-Sandbox'],'explicit-analysis');
    const request=JSON.parse(options.body);assert.equal(request.source_revision,revision);assert.equal(request.node_id,'a');
    return {ok:true,json:async()=>({source_revision:revision,node_id:'a',graph_overlay:{overlay:{status:'measured',metrics:[{name:'entropy',value:1,unit:'bits'}]}},candidate:{status:'available',view:structuredClone(candidateView),manifest:{plan:{operation:'prune'},source_digest:'a',output_digest:'b',feature_impact:{observed_cell_values_changed:false}},highlight:{removed_node_ids:[],collapsed_into:{}},selection_survives:true}})};
  };
  Function(sourceController)();Function(sandboxController)();
  const close=()=>root.dispatchEvent({type:'click',target:{closest:()=>({dataset:{graphAction:'close'}})}});
  return {g,ga,s,sa,root,close,listeners,winListeners,events,viewer:()=>live,sourceCalls:()=>sourceCalls,scienceCalls:()=>scienceCalls};
}
async function waitFor(predicate){for(let i=0;i<100;i++){if(predicate())return;await new Promise(r=>setTimeout(r,5));}assert.fail('Timed out waiting for rendered objects');}
test('source and sandbox share workbench, preserve original metadata and clear resources',async()=>{
  const f=fixture(sharedURL);await f.ga.open.click();assert.equal(f.sourceCalls(),1);
  assert.equal(f.g.surface.children[0]?.className,'pah-ig-workbench',f.g.status.textContent);
  assert.equal(f.ga.fit.hidden,true);assert.equal(f.ga.export.hidden,false); // owner controls are not modified by workbench
  assert.equal(find(f.g.surface,x=>x.textContent==='Open new window'),undefined);
  assert.equal(f.g.rows.children.length,3);assert.equal(f.scienceCalls(),0);
  const first=find(f.g.surface,x=>x.getAttribute('data-node-id')==='a');assert.equal(first.dataset.mlwbHierarchyRole,'active_observed');
  await find(f.g.surface,x=>x.textContent==='Progressive viewport').click();
  await waitFor(()=>f.viewer().coverage.rendering===false);
  assert.equal(f.viewer().coverage.rendered_nodes,2);assert.match(f.g.status.textContent,/Ready/);
  assert.equal(find(f.g.surface,x=>x.getAttribute('data-node-id')==='a').dataset.mlwbHierarchyRole,'active_observed');
  await f.g.rows.children[0].click();assert.equal(JSON.parse(f.g.inspector.textContent).id,'a');assert.equal(f.s.selection.textContent,'a');
  f.s.operation.value='prune';await f.sa.preview.click();assert.equal(f.scienceCalls(),1);
  const preview=f.s['preview-surface'];assert.equal(preview.children[0]?.className,'pah-ig-workbench',f.s.status.textContent);
  assert.equal(f.viewer().snapshot().overlays.nodes.a.metrics[0].value,1);
  assert.ok(find(preview,x=>x.textContent==='Open new window'));
  await find(preview,x=>x.getAttribute('data-node-id')==='b').click();assert.equal(JSON.parse(f.g.inspector.textContent).id,'b');assert.equal(f.s.selection.textContent,'b');
  assert.equal(preview.children.length,1);assert.equal(f.scienceCalls(),1);
  f.close();assert.equal(f.g.surface.children.length,0);assert.equal(preview.children.length,0);assert.equal(f.listeners.size,0);assert.equal(f.winListeners.size,0);
});
test('bare shared renderer compatibility for source and candidate',async()=>{
  const url='data:text/javascript,'+encodeURIComponent(`export {mountInteractiveGraph,validateInteractiveGraphView} from ${JSON.stringify(sharedURL)};`);
  const f=fixture(url);await f.ga.open.click();assert.match(f.g.status.textContent,/Basic shared viewer/);assert.equal(f.ga.fit.hidden,false);
  await f.g.rows.children[0].click();f.s.operation.value='prune';await f.sa.preview.click();assert.match(f.s.status.textContent,/Basic shared candidate viewer/);
  assert.ok(find(f.s['preview-surface'],x=>x.getAttribute('data-node-id')==='b'));
  f.close();assert.equal(f.s['preview-surface'].children.length,0);
});
