const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');

const scriptPath = require('node:path').join(__dirname, '..', 'src/ml_lab/ui/static/ml_lab_workbench_context.js');
const script = fs.readFileSync(scriptPath, 'utf8');

function fakeElement(dataset = {}) {
  return {
    dataset: {...dataset},
    textContent: '',
    title: '',
    hidden: false,
    attrs: {},
    querySelector(selector) {
      if (selector === '[data-mlwb-step-summary]') return this.summary;
      if (selector === '[data-mlwb-dataset-name]') return this.name;
      if (selector === '[data-mlwb-dataset-detail]') return this.detail;
      return null;
    },
    getAttribute(name) { return this.attrs[name] ?? null; },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    removeAttribute(name) { delete this.attrs[name]; },
  };
}

function run(context, {failure = null, timeout = false} = {}) {
  const header = fakeElement();
  header.attrs['data-mlwb-context-url'] = '/api/workbench/context';
  const datasetPanel = fakeElement();
  datasetPanel.name = fakeElement();
  datasetPanel.detail = fakeElement();
  const stageIds = ['data', 'profiling', 'representation', 'comparison', 'tools'];
  const stages = stageIds.map(id => {
    const stage = fakeElement({mlwbStage: id});
    stage.summary = fakeElement();
    stage.summary.textContent = id === 'data' ? 'Choose or inspect a dataset' : 'Uses the selected dataset';
    return stage;
  });
  const document = {
    visibilityState: 'visible',
    querySelector(selector) {
      if (selector === '[data-mlwb-context-url]') return header;
      if (selector === '[data-mlwb-dataset-summary]') return datasetPanel;
      return null;
    },
    querySelectorAll(selector) {
      if (selector === '[data-mlwb-stage]') return stages;
      return [];
    },
    addEventListener() {},
  };
  const window = {
    fetch(_url, options) {
      if (failure) return Promise.reject(failure);
      if (options.signal.aborted) return Promise.reject(new Error('aborted'));
      return Promise.resolve({ok: true, json: async () => context});
    },
    setTimeout(fn) {
      if (timeout) fn();
      return 1;
    },
    clearTimeout() {},
    addEventListener() {},
    location: {href: '/ml'},
  };
  vm.runInNewContext(script, {document, window, AbortController, Map, Array, Number, String});
  return new Promise(resolve => setImmediate(() => resolve({header, datasetPanel, stages})));
}

test('empty and ready responses resolve all workflow labels', async () => {
  const empty = await run({status: 'empty', active_dataset: null, generation: 0});
  assert.equal(empty.stages.find(x => x.dataset.mlwbStage === 'data').summary.textContent,
    'Choose or inspect a dataset');
  assert.equal(empty.stages.find(x => x.dataset.mlwbStage === 'profiling').summary.textContent,
    'Select a dataset in Data first');
  assert.ok(empty.stages.every(x => !x.summary.textContent.includes('Loading')));

  const ready = await run({
    status: 'ready',
    experiment_revision: 3,
    generation: 5,
    active_dataset: {path: 'datasets/tests.csv', rows: 4, columns: 2},
    logical_dataset: {structural_status: 'flat_table'},
  });
  assert.match(ready.header.textContent, /Active dataset: tests\.csv/);
  assert.equal(ready.datasetPanel.name.textContent, 'tests.csv');
  assert.equal(ready.datasetPanel.detail.textContent, '4 rows · 2 columns · verified selection');
  assert.equal(ready.stages.find(x => x.dataset.mlwbStage === 'representation').summary.textContent,
    'Dataset selected · choose a method');
  assert.ok(ready.stages.every(x => !x.summary.textContent.includes('Loading')));
});

test('stale, failed, and timed-out responses settle to clear statuses', async () => {
  const stale = await run({status: 'stale', validation_error: 'source changed'});
  assert.match(stale.header.textContent, /reselect it in Data/);
  assert.equal(stale.stages.find(x => x.dataset.mlwbStage === 'profiling').dataset.state, 'blocked');

  const failed = await run(null, {failure: new Error('offline')});
  assert.match(failed.header.textContent, /status unavailable/);
  assert.ok(failed.stages.every(x => !x.summary.textContent.includes('Loading')));

  const timed = await run(null, {timeout: true});
  assert.match(timed.header.textContent, /timed out/);
  assert.equal(timed.stages.find(x => x.dataset.mlwbStage === 'tools').dataset.state, 'partial');
});
