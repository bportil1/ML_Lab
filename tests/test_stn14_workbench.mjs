import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';

const script = readFileSync(new URL('../src/ml_lab/ui/static/ml_lab_artifact_workbench.js', import.meta.url), 'utf8');

class Element {
  constructor() { this.children = []; this.dataset = {}; this.listeners = {}; this.value = ''; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  setAttribute() {}
  removeAttribute() {}
  matches(selector) { return this.match === selector; }
}

test('inspecting a network checkpoint preserves file and operation binding', async () => {
  const elements = new Map();
  const root = new Element();
  root.dataset = {awbUrl:'/workbench', awbTestOpenUrl:'/workbench/structured-test-checkpoint/open'};
  root.querySelector = selector => {
    if (!elements.has(selector)) elements.set(selector, new Element());
    return elements.get(selector);
  };
  root.querySelectorAll = () => [];
  const get = key => root.querySelector('[data-awb-' + key + ']');
  const state = {root:'/project', selection:{selected_path:'tests.csv', input_path:'input.csv'},
    checkpoints:[
      {id:'root', parent_id:null, label:'Root', path:'root.json', operation_kind:'structured_test_network', input_path:'tests.csv'},
      {id:'child', parent_id:'root', label:'Child', path:'child.json', operation_kind:'structured_test_network', input_path:'tests.csv'},
      {id:'file', parent_id:null, label:'File', path:'file.csv', operation_kind:'checkpoint'}],
    branches:[{tip_id:'child', label:'Root → Child'}], history:[]};
  const requests = [];
  const document = {querySelector:()=>root, createElement:()=>new Element()};
  const fetch = async (url, options) => { requests.push({url, options}); return {ok:true, json:async()=>state}; };
  runInNewContext(script, {document, fetch, URL, window:{location:{href:'http://localhost/ml/'}}});
  await new Promise(resolve => setImmediate(resolve));
  const target = new Element();
  target.match = '[data-awb-branch-select]'; target.value = 'child';
  root.listeners.change({target});
  assert.equal(requests.length, 1);
  assert.equal(get('selected').textContent, '/project/tests.csv');
  assert.equal(get('input').textContent, '/project/input.csv');
  assert.equal(get('history').children.length, 2);
  assert.equal(get('test-open').hidden, false);
  assert.equal(new URL(get('test-open').href).searchParams.get('checkpoint_id'), 'child');
  target.match = '[data-awb-checkpoint-select]'; target.value = 'file';
  root.listeners.change({target});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 2);
  assert.equal(JSON.parse(requests[1].options.body).checkpoint_id, 'file');
  assert.equal(get('test-open').hidden, true);
});
