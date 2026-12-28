import test from 'node:test';
import assert from 'node:assert/strict';
import {sameMatrixSource, cellWasEdited, locateMatrixCell, createTestSelectionBridge}
  from '../src/ml_lab/ui/static/ml_lab_test_selection_bridge.mjs';

const source = {owner:'local', artifact_id:'a', revision:'v1'};
test('source and cell identities survive layout reordering', () => {
  assert.equal(sameMatrixSource(source, {...source, extra:1}), true);
  assert.equal(sameMatrixSource(source, {...source, revision:'v2'}), false);
  const preview = {rows:[{id:'r2'}, {id:'r1'}]};
  assert.deepEqual(locateMatrixCell(preview, ['b','a'], 'r1', 'a'), {row:1,column:1});
  assert.equal(locateMatrixCell(preview, ['b'], 'r1', 'a'), null);
  const ops = [{op:'set_cells', edits:[{row_id:'r1', column_id:'a', value:'x'}]}];
  assert.equal(cellWasEdited(ops, 'r1', 'a'), true);
  assert.equal(cellWasEdited(ops, 'r2', 'a'), false);
});

test('direct page jump keeps the working recipe and selects the exact source cell', async () => {
  const rows = Array.from({length:5}, (_, i) => ({id:'r'+(i+1)}));
  const initial = {source, page:0, page_size:2, page_count:3, rows:rows.slice(0,2), operations:[]};
  const ops = [{op:'rename_column', column_id:'a', title:'A'}];
  const calls = [], focused = [];
  let bridge, listener;
  const root = {
    addEventListener: (_, fn) => { listener = fn; },
    querySelector: selector => {
      const m = selector.match(/data-row="(\d+)".*data-col="(\d+)"/);
      return m && {closest:()=>({querySelector:()=>({title:rows[4].id})}), focus:() => { focused.push([+m[1],+m[2]]); listener({target:{
        matches:()=>true, dataset:{row:m[1],col:m[2]}}}); }, scrollIntoView:()=>{}};
    },
    querySelectorAll: () => [{textContent:'Next page', disabled:false, click:() => {
      bridge.preview({source, operations:ops, page:1, page_size:2});
    }}]
  };
  const previous = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = fn => setImmediate(fn);
  try {
    bridge = createTestSelectionBridge(root, initial, async request => {
      calls.push(request);
      return {...initial, ...request, schema:'pah-shared.matrix-workbench-preview@1',
        rows:rows.slice(request.page*2, request.page*2+2)};
    });
    bridge.attach({getOperations:()=>ops, getLayout:()=>['b','a']});
    let selections = 0;
    bridge.onSelection = () => selections++;
    await bridge.reveal({rowId:'r5', rowNumber:5, columnId:'a'});
    assert.equal(calls[0].page, 2);
    assert.deepEqual(calls[0].operations, ops);
    assert.deepEqual(focused, [[0,1]]);
    assert.equal(selections, 0);
    await assert.rejects(bridge.reveal({rowId:'r5',rowNumber:5,columnId:'hidden'}));
  } finally { globalThis.requestAnimationFrame = previous; }
});
