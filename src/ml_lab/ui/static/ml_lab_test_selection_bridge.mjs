/** Host adapter for the shared matrix workbench's current grid and paging UI.
 * Selection is bound to source row/column IDs, never to display positions.
 */
export function sameMatrixSource(a, b) {
  return !!a && !!b && ['owner', 'artifact_id', 'revision'].every(key => a[key] === b[key]);
}

export function cellWasEdited(operations, rowId, columnId) {
  return (operations || []).some(op => op.op === 'set_cells' &&
    (op.edits || []).some(edit => edit.row_id === rowId && edit.column_id === columnId));
}

export function locateMatrixCell(preview, layout, rowId, columnId) {
  if (!preview || !Array.isArray(layout)) return null;
  const row = preview.rows.findIndex(item => item.id === rowId);
  const column = layout.indexOf(columnId);
  return row < 0 || column < 0 ? null : {row, column};
}

export function createTestSelectionBridge(root, initial, fetchPreview) {
  let preview = initial, workbench = null, pending = null, suppress = false;
  const bridge = {onSelection: null, onNotice: null};
  const notice = text => bridge.onNotice?.(text);
  const operations = () => workbench?.getOperations() || preview.operations || [];
  const layout = () => workbench?.getLayout() || [];
  function focusCell(target) {
    if (!sameMatrixSource(initial.source, preview.source)) throw Error('Matrix source changed; reopen the workspace.');
    const at = locateMatrixCell(preview, layout(), target.rowId, target.columnId);
    if (!at) throw Error('The source cell is outside the visible matrix layout.');
    const cell = root.querySelector(`.matrix-grid td[data-row="${at.row}"][data-col="${at.column}"]`);
    if (!cell || cell.closest('tr')?.querySelector('th')?.title !== target.rowId)
      throw Error('The shared matrix grid does not match the requested source row.');
    suppress = true;
    try { cell.focus({preventScroll:true}); if (target.scroll) cell.scrollIntoView({block:'nearest', inline:'nearest'}); }
    finally { suppress = false; }
    const edited = cellWasEdited(operations(), target.rowId, target.columnId);
    notice(edited ? 'Working cell has edits. The network shows the original source.' : 'Source cell selected in the matrix.');
    return {edited};
  }
  root.addEventListener('focusin', event => {
    if (suppress || !workbench || !event.target.matches?.('.matrix-grid td[data-row][data-col]')) return;
    const cell = event.target, row = preview.rows[Number(cell.dataset.row)], columnId = layout()[Number(cell.dataset.col)];
    if (!row || !columnId || !sameMatrixSource(initial.source, preview.source)) return;
    const rowNumber = preview.page * preview.page_size + Number(cell.dataset.row) + 1;
    bridge.onSelection?.({rowId:row.id, rowNumber, columnId,
      edited:cellWasEdited(operations(), row.id, columnId)});
  });
  bridge.attach = instance => { workbench = instance; };
  bridge.preview = async request => {
    const jump = pending && !pending.started && sameMatrixSource(request.source, initial.source) &&
      JSON.stringify(request.operations) === JSON.stringify(operations()) ? pending : null;
    if (jump) { jump.started = true; clearTimeout(jump.timer); }
    try {
      const result = await fetchPreview(jump ? {...request, page:jump.page} : request);
      if (result.schema !== 'pah-shared.matrix-workbench-preview@1' ||
          !sameMatrixSource(initial.source, result.source)) throw Error('Matrix preview source changed.');
      preview = result;
      if (jump) {
        // The shared workbench renders the returned page after this promise resolves.
        requestAnimationFrame(() => {
          if (pending !== jump) return;
          try { jump.resolve(focusCell(jump)); } catch (error) { jump.reject(error); }
          pending = null;
        });
      }
      return result;
    } catch (error) {
      if (jump && pending === jump) { pending = null; jump.reject(error); }
      throw error;
    }
  };
  bridge.reveal = async ({rowId, rowNumber, columnId, scroll = true}) => {
    if (!workbench || !Number.isSafeInteger(rowNumber) || rowNumber < 1 || !rowId || !columnId)
      throw Error('A source row and column are required.');
    if (!layout().includes(columnId)) throw Error('Select the source column in the matrix layout first.');
    if (pending) throw Error('A matrix page change is already pending.');
    const target = {rowId, columnId, scroll};
    const page = Math.floor((rowNumber - 1) / preview.page_size);
    if (page === preview.page) return focusCell(target);
    if (page >= preview.page_count) throw Error('Source row is outside the matrix.');
    const buttons = [...root.querySelectorAll('.matrix-pagination button')];
    const button = buttons.find(b => b.textContent.trim() === (page > preview.page ? 'Next page' : 'Previous page'));
    if (!button || button.disabled) throw Error('The matrix is busy. Try selecting the cell again.');
    return new Promise((resolve, reject) => {
      pending = {...target, page, resolve, reject, started:false};
      const jump = pending;
      jump.timer = setTimeout(() => {
        if (pending === jump && !jump.started) {
          pending = null; reject(Error('The shared matrix did not start the requested page change.'));
        }
      }, 5000);
      button.click();
    });
  };
  return bridge;
}
