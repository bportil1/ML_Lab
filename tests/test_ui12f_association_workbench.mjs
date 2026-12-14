// Run against the standalone PAH_Shared UI-12E (or newer) source, offline.
import test from 'node:test';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
const sharedURL = pathToFileURL(resolve(process.env.PAH_SHARED_GRAPH_MODULE || '../PAH_Shared/src/pah_shared/static/interactive_graph_view.mjs')).href;
const shared = await import(sharedURL);
assert.equal(typeof shared.mountInteractiveGraphWorkbench, 'function', 'UI-12E shared source required');
const controller = await readFile(new URL('../src/ml_lab/ui/static/ml_lab_structured_network.js',import.meta.url),'utf8');
class Element {
  constructor(name,doc){this.name=name;this.ownerDocument=doc;this.children=[];this.attrs={};this.dataset={};this.listeners={};this.style={};this.text='';this.value='';}
  appendChild(child){child.remove();this.children.push(child);child.parent=this;return child;}
  append(...children){children.forEach(child=>this.appendChild(child));}
  replaceChildren(...children){this.children.forEach(child=>child.parent=null);this.children=[];this.text='';this.append(...children);}
  remove(){if(this.parent){this.parent.children=this.parent.children.filter(x=>x!==this);this.parent=null;}}
  set textContent(value){this.replaceChildren();this.text=String(value);}
  get textContent(){return this.text;}
  setAttribute(k,v){this.attrs[k]=String(v);}
  getAttribute(k){return this.attrs[k]??null;}
  removeAttribute(k){delete this.attrs[k];}
  addEventListener(k,fn){(this.listeners[k]??=[]).push(fn);}
  async fire(k){for(const fn of this.listeners[k]??[])await fn({target:this,preventDefault(){},stopPropagation(){}});}
  click(){return this.fire('click');}
  getBoundingClientRect(){return {left:0,top:0,width:1000,height:580};}
  setPointerCapture(){}
}
function find(root,predicate){if(predicate(root))return root;for(const c of root.children){const found=find(c,predicate);if(found)return found;}}
const revision='sha256:'+'a'.repeat(64);
const nodes=['a','b','c'].map(id=>({id,variable_id:id,entropy_bits:1,support:8}));
const pairs=[['ab','a','b',.8],['ac','a','c',.2],['bc','b','c',null]].map(([id,source_id,target_id,value_bits])=>({id,source_id,target_id,value_bits,support:8,status:value_bits===null?'insufficient_samples':'ok'}));
const report={nodes,pairs,metric:'MI',source_digest:'a'.repeat(64),support:{total_variables:3,pairs_requested:3,pairs_measured:2,aligned_rows:8},joint_dependency:{status:'unavailable',reason:'fixture'}};
const view={schema:'pah-shared.graph-view@1',view_id:'fixture',source_revision:revision,graph_role:'empirical_statistical_association',title:'fixture',nodes:nodes.map(n=>({id:n.id,label:n.id,group:'variables'})),edges:pairs.filter(p=>p.status==='ok').map(p=>({id:p.id,source:p.source_id,target:p.target_id,directed:false,traceable:false})),display:{layout:'circular',coverage:{scope:'exhaustive',total_nodes:3,total_edges:2}},overlays:{nodes:{},edges:{}}};
function fixture(url){
  const listeners=new Map(), win={location:{origin:'http://127.0.0.1'},addEventListener(){},removeEventListener(){}};
  const doc={defaultView:win,fullscreenEnabled:false,createElement(name){return new Element(name,this);},createElementNS(ns,name){return this.createElement(name);},addEventListener(k,fn){listeners.set(k,fn);},removeEventListener(k){listeners.delete(k);}};
  const fields={},actions={},panel=doc.createElement('section');
  for(const name of ['status','variables','conditioning','association-view','surface','graph-controls','results','matrix','inspector','threshold','bins','missing','min-samples','min-stratum','summary','metadata'])fields[name]=doc.createElement('div');
  for(const name of ['compute','export','fit','overview','clear'])actions[name]=doc.createElement('button');
  Object.assign(fields['association-view'],{open:false}); fields.threshold.value='.5';fields.bins.value='{}';
  panel.dataset={revision,networkUrl:'/fixture',sharedGraphUrl:url,sharedMatrixUrl:new URL('readonly_matrix.mjs',sharedURL).href};
  panel.querySelector=s=>s.includes('action=')?actions[s.match(/"([^"]+)"/)[1]]:fields[s.slice(14,-1)];
  doc.querySelector=()=>panel;
  let calls=0;globalThis.document=doc;globalThis.fetch=async()=>{calls++;return {ok:true,json:async()=>structuredClone({source_revision:revision,report,view})};};
  Function(controller)(); // Execute the real classic controller; dynamic import uses local URLs.
  return {fields,actions,listeners,calls:()=>calls};
}
async function opened(f){f.fields['association-view'].open=true;await f.fields['association-view'].fire('toggle');for(let i=0;i<100;i++){if(!f.fields['graph-controls'].hidden)return;await new Promise(r=>setTimeout(r,5));}assert.fail(f.fields.status.textContent);}
test('real shared workbench: lazy graph, filtering, matrix selection, reset and no analysis on display actions',async()=>{
  const f=fixture(sharedURL);await f.actions.compute.click();assert.equal(f.calls(),1);assert.equal(f.fields.surface.children.length,0);
  await opened(f);const shell=f.fields.surface.children[0];assert.equal(shell.className,'pah-ig-workbench');
  assert.ok(f.actions.fit.hidden&&f.actions.overview.hidden);assert.ok(!f.actions.clear.hidden);
  assert.ok(find(shell,x=>x.textContent==='Progressive viewport'));assert.ok(find(shell,x=>x.textContent==='Export supplied graph SVG'));
  assert.ok(find(shell,x=>x.attrs['data-edge-id']==='ab'));assert.equal(find(shell,x=>x.attrs['data-edge-id']==='ac'),undefined);
  const body=f.fields.matrix.children[1];await body.children[0].children[2].children[0].click();assert.equal(JSON.parse(f.fields.inspector.textContent).id,'ab');
  f.fields.threshold.value='0';await f.fields.threshold.fire('change');assert.equal(f.fields.surface.children[0],shell);assert.ok(find(shell,x=>x.attrs['data-edge-id']==='ac'));
  f.fields.threshold.value='-1';await f.fields.threshold.fire('change');await f.actions.clear.click();assert.ok(find(shell,x=>x.attrs['data-edge-id']==='ac'));
  assert.equal(f.calls(),1);assert.equal(f.actions.export.disabled,false);
  await f.fields.variables.fire('change');assert.equal(f.fields.surface.children.length,0);assert.equal(f.listeners.size,0);assert.equal(f.actions.export.disabled,true);
});
test('older shared API remains usable and explicitly identifies basic mode',async()=>{
  const legacy='data:text/javascript,'+encodeURIComponent(`export {mountInteractiveGraph,validateInteractiveGraphView} from ${JSON.stringify(sharedURL)};`);
  const f=fixture(legacy);await f.actions.compute.click();await opened(f);
  assert.ok(!f.actions.fit.hidden&&!f.actions.overview.hidden);assert.match(f.fields.status.textContent,/Basic shared viewer/);
  assert.ok(find(f.fields.surface,x=>x.attrs['data-edge-id']==='ab'));await f.fields.variables.fire('change');assert.equal(f.fields.surface.children.length,0);
});
