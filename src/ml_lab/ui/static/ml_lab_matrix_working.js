/** ML_Lab owner IO only; all layout/editing is provided by PAH_Shared. */
(() => {
  const root = document.getElementById('matrix-working');
  if (!root) return;
  const fetchJson = async (url, body) => {
    const options = {cache:'no-store', headers:{Accept:'application/json'}};
    if (body !== undefined) {
      options.method = 'POST'; options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    const response = await fetch(url, options);
    const payload = await response.json();
    if (!response.ok) throw Error(payload.error || `Request failed (${response.status})`);
    return payload;
  };
  // The test-column preview always reads the original source revision, even
  // when the working matrix has pending edits or a different column order.
  function mountTestColumnPreview(initial, viewer, bridge) {
    if (!root.dataset.testColumnUrl || !Array.isArray(initial.columns)) return;
    const panel = document.createElement('section'); panel.className = 'panel';
    const heading = document.createElement('h3'); heading.textContent = 'Embedded test records';
    const note = document.createElement('p'); note.className = 'muted';
    note.textContent = 'Choose a source column to preview JSON lists or index test objects carrying @ID, including nested objects.';
    const label = document.createElement('label'); label.textContent = 'Test-list column ';
    const select = document.createElement('select');
    const placeholder = document.createElement('option'); placeholder.value = '';
    placeholder.textContent = 'Choose a source column'; select.append(placeholder);
    for (const column of initial.columns) {
      const option = document.createElement('option'); option.value = column.id;
      option.textContent = column.title; select.append(option);
    }
    label.append(select);
    const button = text => { const b = document.createElement('button'); b.type = 'button';
      b.className = 'button secondary'; b.textContent = text; return b; };
    const preview = button('Preview column'), previous = button('Previous'), next = button('Next');
    const status = document.createElement('p'); status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');
    const results = document.createElement('div');
    const navigation = document.createElement('div'); navigation.append(previous, next);
    const indexButton = button('Index test types');
    const indexStatus = document.createElement('p'); indexStatus.setAttribute('role', 'status');
    const indexResults = document.createElement('div');
    if (root.dataset.testIdentityUrl) panel.append(heading, note, label, preview, indexButton,
      status, results, navigation, indexStatus, indexResults);
    else panel.append(heading, note, label, preview, status, results, navigation);
    let indexGeneration = 0;
    const pointer = path => '/' + path.map(part => String(part).replace(/~/g, '~0').replace(/\//g, '~1')).join('/');
    function indexButtonFor(text, action) {
      const b = button(text); b.addEventListener('click', action); return b;
    }
    async function loadIndex(mode = 'types', offset = 0, typeId = null) {
      const generation = ++indexGeneration;
      indexResults.replaceChildren(); indexStatus.textContent = 'Reading test occurrences…';
      try {
        const body = {source:initial.source, column_id:select.value, mode, offset, limit:20};
        if (mode === 'occurrences') body.type_id = typeId;
        const data = await fetchJson(root.dataset.testIdentityUrl, body);
        if (generation !== indexGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-identity@1') throw Error('Unexpected identity response');
        const summary = data.summary;
        indexStatus.textContent = `${summary.types} test types · ${summary.occurrences} occurrences · ${summary.rows} source rows`;
        if (mode === 'occurrences') indexResults.append(indexButtonFor('All test types', () => loadIndex()));
        else if (summary.unidentified_occurrences) indexResults.append(indexButtonFor(
          `Unidentified occurrences (${summary.unidentified_occurrences})`, () => loadIndex('occurrences', 0, null)));
        if (Object.keys(summary.diagnostics).length) {
          const diagnostics = document.createElement('p');
          diagnostics.textContent = 'Source diagnostics · ' + Object.entries(summary.diagnostics)
            .map(([key, count]) => `${key.replaceAll('_', ' ')}: ${count}`).join(' · ');
          indexResults.append(diagnostics);
        }
        const list = document.createElement('ul');
        for (const item of data.items) {
          const li = document.createElement('li');
          if (mode === 'types') {
            li.append(indexButtonFor(`${item.id_text}${item.id_text_truncated ? '…' : ''} · ${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadIndex('occurrences', 0, item.type_id)));
          } else {
            li.append(indexButtonFor(`Row ${item.row_number} · ${pointer(item.path)} · ${item.identity_status}`, async () => {
              const detailGeneration = ++indexGeneration;
              indexStatus.textContent = 'Reading source occurrence…';
              try {
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:item.row_id, path:item.path, occurrence_id:item.occurrence_id
                });
                if (detailGeneration !== indexGeneration) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json;
                const old = indexResults.querySelector('[data-test-detail]');
                if (old) old.remove();
                const block = document.createElement('div'); block.dataset.testDetail = 'true';
                block.append(pre); indexResults.append(block);
                indexStatus.textContent = `Source row ${item.row_number} · ${pointer(item.path)}`;
              } catch (error) { if (detailGeneration === indexGeneration) indexStatus.textContent = error.message; }
            }));
          }
          list.append(li);
        }
        indexResults.append(list);
        if (data.previous_offset != null) indexResults.append(indexButtonFor('Previous results',
          () => loadIndex(mode, data.previous_offset, typeId)));
        if (data.next_offset != null) indexResults.append(indexButtonFor('Next results',
          () => loadIndex(mode, data.next_offset, typeId)));
      } catch (error) { if (generation === indexGeneration) indexStatus.textContent = error.message; }
    }
    indexButton.addEventListener('click', () => { if (select.value) loadIndex(); });
    let relationshipGeneration = 0, selectedRules = [];
    const relationshipButton = button('Choose relationship rules');
    const relationshipPreview = button('Preview relationships');
    const relationshipStatus = document.createElement('p'); relationshipStatus.setAttribute('role', 'status');
    const relationshipOptions = document.createElement('div'), relationshipResults = document.createElement('div');
    if (root.dataset.testRelationshipsUrl) panel.append(relationshipButton, relationshipOptions,
      relationshipPreview, relationshipStatus, relationshipResults);
    function relationshipLabel(rule) {
      const field = rule.field == null ? 'source list' : `field ${JSON.stringify(rule.field)}`;
      return rule.kind === 'nested' ? `Parent to child in ${field}` : `Adjacent entries in ${field}`;
    }
    async function chooseRelationships(initialRules = []) {
      const generation = ++relationshipGeneration;
      selectedRules = []; resetNetwork(); relationshipOptions.replaceChildren(); relationshipResults.replaceChildren();
      relationshipPreview.disabled = true; relationshipStatus.textContent = 'Finding available source rules…';
      try {
        const data = await fetchJson(root.dataset.testRelationshipsUrl, {
          source:initial.source, column_id:select.value, mode:'options'
        });
        if (generation !== relationshipGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-relationships@1') throw Error('Unexpected relationship response');
        relationshipStatus.textContent = data.options.length
          ? 'Select the rules that describe your source. No rules are selected automatically.'
          : 'No supported adjacent or nested relationships were found.';
        if (data.unidentified_occurrences) relationshipStatus.textContent +=
          ` ${data.unidentified_occurrences} unidentified occurrences are excluded from links.`;
        if (root.dataset.testNetworkUrl) networkBuild.disabled = false;
        const checks = [];
        for (const option of data.options) {
          const label = document.createElement('label'), check = document.createElement('input');
          check.type = 'checkbox';
          check.checked = initialRules.some(rule => rule.kind === option.rule.kind && rule.field === option.rule.field);
          label.append(check, document.createTextNode(` ${relationshipLabel(option.rule)} · ${option.candidate_edges} candidates`));
          const line = document.createElement('div'); line.append(label); relationshipOptions.append(line);
          checks.push([check, option.rule]);
          check.addEventListener('change', () => {
            relationshipGeneration++; resetNetwork(); networkBuild.disabled = !root.dataset.testNetworkUrl;
            relationshipResults.replaceChildren();
            selectedRules = checks.filter(([input]) => input.checked).map(([, rule]) => rule);
            relationshipPreview.disabled = !selectedRules.length;
          });
        }
        selectedRules = checks.filter(([input]) => input.checked).map(([, rule]) => rule);
        relationshipPreview.disabled = !selectedRules.length;
        if (initialRules.length) relationshipStatus.textContent = 'Restored checkpoint relationship rules.';
      } catch (error) { if (generation === relationshipGeneration) relationshipStatus.textContent = error.message; }
    }
    async function previewRelationships(offset = 0) {
      const generation = ++relationshipGeneration;
      relationshipResults.replaceChildren(); relationshipStatus.textContent = 'Reading selected relationships…';
      try {
        const data = await fetchJson(root.dataset.testRelationshipsUrl, {
          source:initial.source, column_id:select.value, mode:'preview', rules:selectedRules, offset, limit:20
        });
        if (generation !== relationshipGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-relationships@1') throw Error('Unexpected relationship response');
        relationshipStatus.textContent = `${data.total_edges} directed relationships · ${data.record_count} source rows`;
        const list = document.createElement('ul');
        const typeLabel = endpoint => endpoint.id_text + (endpoint.id_text_truncated ? '…' : '');
        for (const edge of data.edges) {
          const li = document.createElement('li');
          li.append(document.createTextNode(`Row ${edge.source.row_number} · ${relationshipLabel(edge)} · `));
          for (const [index, endpoint] of [edge.source, edge.target].entries()) {
            if (index) li.append(document.createTextNode(' → '));
            li.append(indexButtonFor(`${typeLabel(endpoint)} (${pointer(endpoint.path)})`, async () => {
              const detailGeneration = ++relationshipGeneration;
              try {
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                });
                if (detailGeneration !== relationshipGeneration) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json;
                const old = relationshipResults.querySelector('[data-edge-detail]'); if (old) old.remove();
                pre.dataset.edgeDetail = 'true'; relationshipResults.append(pre);
              } catch (error) { if (detailGeneration === relationshipGeneration) relationshipStatus.textContent = error.message; }
            }));
          }
          list.append(li);
        }
        relationshipResults.append(list);
        if (data.previous_offset != null) relationshipResults.append(indexButtonFor('Previous relationships',
          () => previewRelationships(data.previous_offset)));
        if (data.next_offset != null) relationshipResults.append(indexButtonFor('Next relationships',
          () => previewRelationships(data.next_offset)));
      } catch (error) { if (generation === relationshipGeneration) relationshipStatus.textContent = error.message; }
    }
    let testGraphViewer = null, testGraphObserver = null;
    function destroyTestGraph() {
      testGraphObserver?.disconnect(); testGraphObserver = null;
      testGraphViewer?.destroy(); testGraphViewer = null;
    }
    let networkGeneration = 0, networkRules = null, networkId = null, activeTestCheckpoint = null;
    const networkBuild = button('Build dataset network'), networkStatus = document.createElement('p');
    networkStatus.setAttribute('role', 'status');
    const networkResults = document.createElement('div');
    const syncLabel = document.createElement('label'), syncToggle = document.createElement('input');
    syncToggle.type = 'checkbox'; syncToggle.checked = true;
    syncLabel.append(syncToggle, document.createTextNode(' Sync matrix and source network'));
    const syncStatus = document.createElement('p'); syncStatus.setAttribute('role', 'status');
    syncStatus.textContent = 'Build the dataset network, then select a cell in the test column.';
    bridge.onNotice = text => { syncStatus.textContent = text; };
    async function revealSource(endpoint, scroll = true) {
      try {
        await bridge.reveal({rowId:endpoint.row_id, rowNumber:endpoint.row_number,
          columnId:select.value, scroll});
      } catch (error) { syncStatus.textContent = error.message; }
    }

    networkBuild.disabled = true;
    if (root.dataset.testNetworkUrl) panel.append(networkBuild, syncLabel, syncStatus, networkStatus, networkResults);
    function resetNetwork() {
      clearTimeout(syncTimer); lastSourceRow = null;
      destroyTestGraph();
      networkGeneration++; networkRules = null; networkId = null;
      networkResults.replaceChildren(); networkStatus.textContent = ''; networkBuild.disabled = true;
    }
    function networkLabel(text, truncated) { return text + (truncated ? '…' : ''); }
    async function loadNetwork(mode = 'components', offset = 0, componentId = null, edgeId = null) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading dataset network…';
      try {
        const body = {source:initial.source, column_id:select.value, rules:networkRules, mode, offset, limit:20};
        if (mode === 'nodes' || mode === 'edges') body.component_id = componentId;
        if (mode === 'edge_occurrences') body.edge_id = edgeId;
        const data = await fetchJson(root.dataset.testNetworkUrl, body);
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-network@1' || (networkId && data.graph_id !== networkId))
          throw Error('Network identity changed. Rebuild the network.');
        networkId = data.graph_id;
        const summary = data.summary;
        networkStatus.textContent = `${summary.types} types · ${summary.directed_edges} directed edges · ` +
          `${summary.edge_occurrences} edge occurrences · ${summary.weak_components} components · ` +
          `${summary.isolated_types} isolated types`;
        if (Object.keys(summary.diagnostics).length) networkStatus.textContent +=
          ' · Source diagnostics: ' + Object.entries(summary.diagnostics)
            .map(([key, count]) => `${key.replaceAll('_', ' ')}: ${count}`).join(', ');
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Components', () => loadNetwork('components')),
          indexButtonFor('All types', () => loadNetwork('nodes')),
          indexButtonFor('All edges', () => loadNetwork('edges')));
        if (root.dataset.testGraphUrl) nav.append(indexButtonFor('Network graph', () => loadTestGraph()));
        if (root.dataset.testStatisticsUrl) nav.append(indexButtonFor('Frequency statistics', () => loadStatistics()));
        if (root.dataset.testPatternsUrl) nav.append(indexButtonFor('Sequences and subtrees', () => loadPatterns()));
        if (root.dataset.testMotifsUrl) nav.append(indexButtonFor('Partial paths and forks', () => loadMotifs()));
        if (root.dataset.testAttributesUrl) nav.append(indexButtonFor('Attribute profiles', () => loadAttributes()));
        if (componentId) nav.append(indexButtonFor('Component types', () => loadNetwork('nodes', 0, componentId)),
          indexButtonFor('Component edges', () => loadNetwork('edges', 0, componentId)));
        networkResults.append(nav);
        const list = document.createElement('ul');
        for (const item of data.items) {
          const li = document.createElement('li');
          if (mode === 'components') {
            li.append(indexButtonFor(`${item.type_count} types · ${item.edge_count} edges · ${item.occurrence_count} occurrences`,
              () => loadNetwork('nodes', 0, item.component_id)));
          } else if (mode === 'nodes') {
            li.textContent = `${networkLabel(item.id_text, item.id_text_truncated)} · ${item.occurrence_count} occurrences · ` +
              `${item.record_count} rows${item.isolated ? ' · isolated' : ''}`;
          } else if (mode === 'edges') {
            li.append(indexButtonFor(`${networkLabel(item.source_label, item.source_label_truncated)} → ` +
              `${networkLabel(item.target_label, item.target_label_truncated)} · ${relationshipLabel(item)} · ` +
              `${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadNetwork('edge_occurrences', 0, null, item.edge_id)));
          } else {
            li.append(document.createTextNode(`Row ${item.source.row_number} · ${pointer(item.source.path)} → ` +
              `${pointer(item.target.path)} `));
            if (root.dataset.testSelectionGraphUrl) li.append(indexButtonFor('Select in matrix', () => revealSource(item.source)));
            if (root.dataset.testSelectionGraphUrl) li.append(indexButtonFor('Open source row',
              () => loadSourceRow(item.source.row_id, item.source.occurrence_id)));
            li.append(indexButtonFor('Inspect source', async () => {
              const detailGeneration = ++networkGeneration;
              try {
                const endpoint = item.source;
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                });
                if (detailGeneration !== networkGeneration) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json; li.append(pre);
              } catch (error) { if (detailGeneration === networkGeneration) networkStatus.textContent = error.message; }
            }));
            li.append(indexButtonFor('Inspect target', async () => {
              const detailGeneration = ++networkGeneration;
              try {
                const endpoint = item.target;
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                });
                if (detailGeneration !== networkGeneration) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json; li.append(pre);
              } catch (error) { if (detailGeneration === networkGeneration) networkStatus.textContent = error.message; }
            }));
          }
          list.append(li);
        }
        networkResults.append(list);
        if (data.previous_offset != null) networkResults.append(indexButtonFor('Previous network results',
          () => loadNetwork(mode, data.previous_offset, componentId, edgeId)));
        if (data.next_offset != null) networkResults.append(indexButtonFor('Next network results',
          () => loadNetwork(mode, data.next_offset, componentId, edgeId)));
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    const metricLabels = {nodes:'Identified instances', edges:'Relationship occurrences',
      components:'Weak components', depth:'Directed depth', roots:'Roots', leaves:'Leaves',
      branching_nodes:'Branching nodes', unidentified:'Unidentified instances'};
    const percent = value => value == null ? '—' : (100 * value).toFixed(2) + '%';
    const number = value => value == null ? '—' : Number(value).toLocaleString(undefined, {maximumFractionDigits:3});
    async function loadStatistics(mode = 'summary', offset = 0, metric = null) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Calculating frequency statistics…';
      try {
        const body = {source:initial.source, column_id:select.value, rules:networkRules, mode, offset, limit:20};
        if (mode === 'distribution') body.metric = metric;
        const data = await fetchJson(root.dataset.testStatisticsUrl, body);
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-statistics@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        const s = data.summary;
        networkStatus.textContent = `Frequency statistics · ${s.source_rows} source rows · ` +
          `${s.valid_list_rows} valid lists · ${s.excluded_cell_rows} excluded cells`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Network', () => loadNetwork('components')),
          indexButtonFor('Summary', () => loadStatistics()),
          indexButtonFor('Type frequencies', () => loadStatistics('types')),
          indexButtonFor('Edge frequencies', () => loadStatistics('edges')),
          indexButtonFor('Source records', () => loadStatistics('records')));
        networkResults.append(nav);
        if (mode === 'summary') {
          const note = document.createElement('p');
          note.textContent = `Identified occurrences: ${s.identified_occurrences} · Rows with identified tests: ` +
            `${s.rows_with_identified_tests} · Rows with relationships: ${s.rows_with_relationships} · ` +
            `Cyclic rows: ${s.cyclic_rows}. Depth is measured in edges within each source row.`;
          networkResults.append(note);
          const list = document.createElement('ul');
          for (const [key, values] of Object.entries(s.metrics)) {
            const li = document.createElement('li');
            li.append(indexButtonFor(metricLabels[key] || key, () => loadStatistics('distribution', 0, key)),
              document.createTextNode(` · n=${values.count} · min ${number(values.min)} · median ` +
                `${number(values.median)} · mean ${number(values.mean)} · max ${number(values.max)}`));
            list.append(li);
          }
          networkResults.append(list);
          return;
        }
        const list = document.createElement('ul');
        for (const item of data.items) {
          const li = document.createElement('li');
          if (mode === 'types' || mode === 'edges') {
            const label = mode === 'types' ? networkLabel(item.id_text, item.id_text_truncated)
              : `${networkLabel(item.source_label, item.source_label_truncated)} → ` +
                networkLabel(item.target_label, item.target_label_truncated);
            li.append(document.createTextNode(`${label} · ${item.occurrence_count} occurrences · ` +
              `${item.record_count} rows · ${percent(item.record_prevalence)} of all rows · ` +
              `${percent(item.valid_list_prevalence)} of valid lists · ${percent(item.occurrence_share)} of occurrences `));
            if (mode === 'edges') li.append(indexButtonFor('Trace', () => loadNetwork('edge_occurrences', 0, null, item.edge_id)));
          } else if (mode === 'records') {
            li.textContent = `Row ${item.row_number} · ${item.nodes} nodes · ${item.edges} edges · ` +
              `${item.components} components · depth ${item.depth == null ? item.depth_status : item.depth}`;
          } else li.textContent = `${metricLabels[metric]} = ${item.value} · ${item.rows} rows`;
          list.append(li);
        }
        networkResults.append(list);
        if (data.previous_offset != null) networkResults.append(indexButtonFor('Previous statistics',
          () => loadStatistics(mode, data.previous_offset, metric)));
        if (data.next_offset != null) networkResults.append(indexButtonFor('Next statistics',
          () => loadStatistics(mode, data.next_offset, metric)));
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    async function loadPatterns(mode = 'summary', offset = 0, patternId = null) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading observed patterns…';
      try {
        const body = {source:initial.source, column_id:select.value, rules:networkRules, mode, offset, limit:20};
        if (patternId) body.pattern_id = patternId;
        const data = await fetchJson(root.dataset.testPatternsUrl, body);
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-patterns@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        const s = data.summary;
        networkStatus.textContent = `${s.sequence_patterns} ordered runs · ${s.subtree_patterns} rooted subtrees · ` +
          `${s.nonleaf_subtree_patterns} non-leaf subtree patterns`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Network', () => loadNetwork('components')),
          indexButtonFor('Pattern summary', () => loadPatterns()),
          indexButtonFor('Ordered runs', () => loadPatterns('sequences')),
          indexButtonFor('Rooted subtrees', () => loadPatterns('subtrees')));
        if (patternId) {
          const kind = mode.startsWith('sequence_') ? 'sequence' : 'subtree';
          if (root.dataset.testMatchGraphUrl) nav.append(indexButtonFor('Highlight matches', () => loadMatchGraph(kind, patternId)));
          nav.append(indexButtonFor('Pattern members', () => loadPatterns(kind + '_members', 0, patternId)),
            indexButtonFor('Source occurrences', () => loadPatterns(kind + '_occurrences', 0, patternId)));
        }
        networkResults.append(nav);
        if (mode === 'summary') {
          const note = document.createElement('p');
          note.textContent = 'Ordered runs are maximal adjacent sequences within a source list. Rooted subtrees include all identified descendants through selected nested rules, including leaves. Merged network paths are not counted as observations.';
          networkResults.append(note);
          return;
        }
        const list = document.createElement('ul');
        for (const [itemIndex, item] of data.items.entries()) {
          const li = document.createElement('li');
          if (mode === 'sequences' || mode === 'subtrees') {
            const sequence = mode === 'sequences';
            const label = sequence
              ? item.preview.map(n => networkLabel(n.id_text, n.id_text_truncated)).join(' → ') +
                (item.preview_truncated ? ' → …' : '')
              : networkLabel(item.root_label, item.root_label_truncated) + ` · ${item.node_count} nodes · depth ${item.depth}`;
            li.append(indexButtonFor(label + ` · ${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadPatterns(sequence ? 'sequence_occurrences' : 'subtree_occurrences', 0, item.pattern_id)));
            if (root.dataset.testMatchGraphUrl) li.append(indexButtonFor('Highlight',
              () => loadMatchGraph(sequence ? 'sequence' : 'subtree', item.pattern_id)));
          } else if (mode.endsWith('_members')) {
            li.textContent = mode === 'sequence_members'
              ? `${item.position + 1}. ${networkLabel(item.id_text, item.id_text_truncated)}`
              : `${pointer(item.relative_path)} · ${networkLabel(item.id_text, item.id_text_truncated)} · depth ${item.depth}`;
          } else {
            const endpoints = mode === 'sequence_occurrences' ? [item.start, item.end] : [item.root];
            if (root.dataset.testMatchGraphUrl) li.append(indexButtonFor('Highlight this match',
              () => loadMatchGraph(mode.startsWith('sequence') ? 'sequence' : 'subtree', patternId, offset + itemIndex)));
            li.append(document.createTextNode(`Row ${endpoints[0].row_number} · ` +
              endpoints.map(n => pointer(n.path)).join(' → ') + ' '));
            for (const [i, endpoint] of endpoints.entries()) {
              li.append(indexButtonFor(endpoints.length === 1 ? 'Inspect root' : i ? 'Inspect end' : 'Inspect start', async () => {
                const detailGeneration = ++networkGeneration;
                try {
                  const detail = await fetchJson(root.dataset.testIdentityUrl, {
                    source:initial.source, column_id:select.value, mode:'inspect',
                    row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                  });
                  if (detailGeneration !== networkGeneration) return;
                  const pre = document.createElement('pre'); pre.textContent = detail.instance_json; li.append(pre);
                } catch (error) { if (detailGeneration === networkGeneration) networkStatus.textContent = error.message; }
              }));
            }
          }
          list.append(li);
        }
        networkResults.append(list);
        if (data.previous_offset != null) networkResults.append(indexButtonFor('Previous patterns',
          () => loadPatterns(mode, data.previous_offset, patternId)));
        if (data.next_offset != null) networkResults.append(indexButtonFor('Next patterns',
          () => loadPatterns(mode, data.next_offset, patternId)));
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    async function loadMotifs(mode = 'summary', offset = 0, patternId = null, minRows = 2) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading partial patterns…';
      try {
        const body = {source:initial.source, column_id:select.value, rules:networkRules,
          mode, offset, limit:20, min_rows:minRows};
        if (patternId) body.pattern_id = patternId;
        const data = await fetchJson(root.dataset.testMotifsUrl, body);
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-motifs@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        const s = data.summary;
        networkStatus.textContent = `${s.recurring_paths} recurring paths · ${s.recurring_forks} recurring forks`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Network', () => loadNetwork('components')),
          indexButtonFor('Partial pattern summary', () => loadMotifs()),
          indexButtonFor('Paths', () => loadMotifs('paths', 0, null, minRows)),
          indexButtonFor('Forks', () => loadMotifs('forks', 0, null, minRows)),
          indexButtonFor(minRows === 1 ? 'Show recurring only' : 'Show all patterns',
            () => loadMotifs(mode.startsWith('path') ? 'paths' : mode.startsWith('fork') ? 'forks' : 'summary',
              0, null, minRows === 1 ? 2 : 1)));
        if (patternId) {
          const kind = mode.startsWith('path') ? 'path' : 'fork';
          if (root.dataset.testMatchGraphUrl) nav.append(indexButtonFor('Highlight matches', () => loadMatchGraph(kind, patternId)));
          nav.append(indexButtonFor('Members', () => loadMotifs(kind + '_members', 0, patternId, minRows)),
            indexButtonFor('Source occurrences', () => loadMotifs(kind + '_occurrences', 0, patternId, minRows)));
        }
        networkResults.append(nav);
        if (mode === 'summary') {
          const note = document.createElement('p');
          note.textContent = 'Paths follow at least two nested edges. Forks contain a parent and two distinct direct children. Recurring means present in at least two source rows.';
          networkResults.append(note);
          return;
        }
        const list = document.createElement('ul');
        for (const [itemIndex, item] of data.items.entries()) {
          const li = document.createElement('li');
          if (mode === 'paths' || mode === 'forks') {
            const label = mode === 'paths'
              ? networkLabel(item.start.id_text, item.start.id_text_truncated) + ' → … → ' +
                networkLabel(item.end.id_text, item.end.id_text_truncated) + ` · ${item.node_count} nodes`
              : networkLabel(item.root.id_text, item.root.id_text_truncated) + ' → {' +
                item.children.map(n => networkLabel(n.id_text, n.id_text_truncated)).join(', ') + '}';
            li.append(indexButtonFor(label + ` · ${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadMotifs(mode === 'paths' ? 'path_occurrences' : 'fork_occurrences', 0, item.pattern_id, minRows)));
            if (root.dataset.testMatchGraphUrl) li.append(indexButtonFor('Highlight',
              () => loadMatchGraph(mode === 'paths' ? 'path' : 'fork', item.pattern_id)));
          } else if (mode.endsWith('_members')) {
            li.textContent = (item.field == null ? '' : item.field + ' · ') +
              networkLabel(item.id_text, item.id_text_truncated);
          } else {
            const endpoints = mode === 'path_occurrences' ? [item.start, item.end] : [item.root, ...item.children];
            if (root.dataset.testMatchGraphUrl) li.append(indexButtonFor('Highlight this match',
              () => loadMatchGraph(mode.startsWith('path') ? 'path' : 'fork', patternId, offset + itemIndex)));
            li.append(document.createTextNode(`Row ${item.row_number} · ` + endpoints.map(n => pointer(n.path)).join(' · ') + ' '));
            for (const endpoint of endpoints) {
              li.append(indexButtonFor('Inspect ' + networkLabel(endpoint.id_text, endpoint.id_text_truncated), async () => {
                const detailGeneration = ++networkGeneration;
                try {
                  const detail = await fetchJson(root.dataset.testIdentityUrl, {
                    source:initial.source, column_id:select.value, mode:'inspect',
                    row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                  });
                  if (detailGeneration !== networkGeneration) return;
                  const pre = document.createElement('pre'); pre.textContent = detail.instance_json; li.append(pre);
                } catch (error) { if (detailGeneration === networkGeneration) networkStatus.textContent = error.message; }
              }));
            }
          }
          list.append(li);
        }
        networkResults.append(list);
        if (data.previous_offset != null) networkResults.append(indexButtonFor('Previous motifs',
          () => loadMotifs(mode, data.previous_offset, patternId, minRows)));
        if (data.next_offset != null) networkResults.append(indexButtonFor('Next motifs',
          () => loadMotifs(mode, data.next_offset, patternId, minRows)));
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    async function loadAttributes(mode = 'types', offset = 0, typeId = null, contextId = null, attribute = null) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading attribute profiles…';
      try {
        const body = {source:initial.source, column_id:select.value, rules:networkRules, mode, offset, limit:20};
        if (!['summary', 'types'].includes(mode)) body.type_id = typeId;
        if (['attributes', 'values', 'occurrences'].includes(mode)) body.context_id = contextId;
        if (mode === 'values') body.attribute = attribute;
        const data = await fetchJson(root.dataset.testAttributesUrl, body);
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-attributes@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        networkStatus.textContent = `Attribute profiles · ${data.summary.types} test types · ` +
          `${data.summary.identified_occurrences} identified occurrences` +
          (typeId ? ` · ${networkLabel(data.selected_type.id_text, data.selected_type.id_text_truncated)} · ` +
            `${data.summary.selected_occurrences} selected` : '') +
          (data.selected_context ? ` · ${data.selected_context.kind} context` : '') +
          (attribute != null ? ` · ${JSON.stringify(attribute)}` : '');
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Network', () => loadNetwork('components')),
          indexButtonFor('All test types', () => loadAttributes()));
        if (typeId) nav.append(indexButtonFor('Incoming contexts', () => loadAttributes('contexts', 0, typeId)),
          indexButtonFor('All attributes for type', () => loadAttributes('attributes', 0, typeId)),
          indexButtonFor('Selected source occurrences', () => loadAttributes('occurrences', 0, typeId, contextId)));
        if (contextId) nav.append(indexButtonFor('Context attributes',
          () => loadAttributes('attributes', 0, typeId, contextId)));
        if (attribute != null) nav.append(indexButtonFor('Attribute values',
          () => loadAttributes('values', 0, typeId, contextId, attribute)));
        networkResults.append(nav);
        const list = document.createElement('ul');
        for (const item of data.items) {
          const li = document.createElement('li');
          if (mode === 'types') {
            li.append(indexButtonFor(networkLabel(item.id_text, item.id_text_truncated) +
              ` · ${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadAttributes('attributes', 0, item.type_id)));
          } else if (mode === 'contexts') {
            const label = item.kind === 'entry' ? 'No selected incoming relationship'
              : `${item.kind} · ${JSON.stringify(item.field)} · from ` +
                networkLabel(item.source_label, item.source_label_truncated);
            li.append(indexButtonFor(label + ` · ${item.occurrence_count} occurrences · ${item.record_count} rows`,
              () => loadAttributes('attributes', 0, typeId, item.context_id)));
          } else if (mode === 'attributes') {
            const kinds = Object.entries(item.kind_counts).map(([kind, count]) => kind + ': ' + count).join(' · ');
            li.append(indexButtonFor(JSON.stringify(item.attribute) + ` · ${item.present_count} present · ` +
              `${item.missing_count} missing · ${item.distinct_scalar_values} distinct non-null scalars`,
              () => loadAttributes('values', 0, typeId, contextId, item.attribute)));
            li.append(document.createTextNode(' · ' + kinds +
              (item.numeric_min == null ? '' : ` · numeric range ${item.numeric_min} to ${item.numeric_max}`)));
          } else if (mode === 'values') {
            li.textContent = networkLabel(item.text, item.text_truncated) +
              ` · ${item.kind} · ${item.occurrence_count} occurrences · ${item.record_count} rows`;
          } else if (mode === 'occurrences') {
            if (root.dataset.testSelectionGraphUrl) li.append(indexButtonFor('Select in matrix', () => revealSource(item)));
            if (root.dataset.testSelectionGraphUrl) li.append(indexButtonFor('Open source row',
              () => loadSourceRow(item.row_id, item.occurrence_id)));
            li.append(indexButtonFor(`Row ${item.row_number} · ${pointer(item.path)}`, async () => {
              const detailGeneration = ++networkGeneration;
              try {
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:item.row_id, path:item.path, occurrence_id:item.occurrence_id
                });
                if (detailGeneration !== networkGeneration) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json; li.append(pre);
              } catch (error) { if (detailGeneration === networkGeneration) networkStatus.textContent = error.message; }
            }));
          }
          list.append(li);
        }
        if (mode === 'contexts') {
          const note = document.createElement('p');
          note.textContent = 'An occurrence can have multiple selected incoming contexts. Context counts may overlap.';
          networkResults.append(note);
        }
        networkResults.append(list);
        if (data.previous_offset != null) networkResults.append(indexButtonFor('Previous profiles',
          () => loadAttributes(mode, data.previous_offset, typeId, contextId, attribute)));
        if (data.next_offset != null) networkResults.append(indexButtonFor('Next profiles',
          () => loadAttributes(mode, data.next_offset, typeId, contextId, attribute)));
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    let syncTimer = null, lastSourceRow = null;
    function leaveSourceRow() { clearTimeout(syncTimer); lastSourceRow = null; }
    syncToggle.addEventListener('change', () => {
      clearTimeout(syncTimer);
      syncStatus.textContent = syncToggle.checked ? 'Selection sync enabled.' : 'Selection sync paused.';
    });
    bridge.onSelection = selection => {
      clearTimeout(syncTimer);
      if (!syncToggle.checked || !networkId || selection.columnId !== select.value) return;
      if (selection.edited) {
        networkGeneration++; lastSourceRow = null;
        syncStatus.textContent = 'Working cell has edits. The network uses the original source.';
        syncStatus.append(indexButtonFor('Show original source row', () => loadSourceRow(selection.rowId)));
        return;
      }
      if (lastSourceRow === selection.rowId) return;
      // Invalidate any in-flight network view before the debounced request.
      networkGeneration++;
      syncStatus.textContent = `Matrix row ${selection.rowNumber} selected.`;
      syncTimer = setTimeout(() => loadSourceRow(selection.rowId), 180);
    };
    async function loadSourceRow(rowId, occurrenceId = null, page = 0) {
      clearTimeout(syncTimer);
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading source row graph…';
      try {
        const data = await fetchJson(root.dataset.testSelectionGraphUrl, {
          source:initial.source, column_id:select.value, rules:networkRules,
          row_id:rowId, occurrence_id:occurrenceId, page
        });
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-selection-graph@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        lastSourceRow = rowId;
        networkStatus.textContent = `Source row ${data.row_number} · ${data.row_nodes} instances · ${data.row_edges} relationships`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Dataset network', () => { lastSourceRow = null; loadTestGraph(); }),
          indexButtonFor('Select matrix cell', () => revealSource({row_id:rowId, row_number:data.row_number})));
        if (page > 0) nav.append(indexButtonFor('Previous row page', () => loadSourceRow(rowId, occurrenceId, page - 1)));
        if (page + 1 < data.page_count) nav.append(indexButtonFor('Next row page', () => loadSourceRow(rowId, occurrenceId, page + 1)));
        const note = document.createElement('p');
        note.textContent = `Original source cell · row graph page ${page + 1} of ${data.page_count}. Select an instance to inspect it.`;
        const surface = document.createElement('div'); surface.className = 'ml-stn-match';
        const inspector = document.createElement('div'); inspector.setAttribute('role', 'status');
        networkResults.append(nav, note, surface, inspector);
        if (!data.row_nodes) { inspector.textContent = 'No identified test instances in this source cell.'; return; }
        const paint = () => {
          for (const el of surface.querySelectorAll('[data-node-id]')) {
            const item = data.inspector.nodes[el.getAttribute('data-node-id')];
            if (item) el.style.setProperty('--ml-stn-match-fill', item.matched ? '#f9c761' : '#e9edf2');
          }
        };
        const module = await import(root.dataset.sharedGraphUrl);
        if (generation !== networkGeneration) return;
        module.validateInteractiveGraphView(data.view);
        testGraphViewer = module.mountInteractiveGraph(surface, data.view, {
          onSelect: ({kind, id, source_revision}) => {
            if (generation !== networkGeneration || source_revision !== networkId) return;
            const item = data.inspector[kind === 'node' ? 'nodes' : 'edges'][id];
            if (!item) return;
            const endpoint = kind === 'node' ? item : item.source;
            inspector.replaceChildren(document.createTextNode(
              `Row ${endpoint.row_number} · ${networkLabel(endpoint.id_text, endpoint.id_text_truncated)} · ${pointer(endpoint.path)} `));
            inspector.append(indexButtonFor('Select in matrix', () => revealSource(endpoint)));
            if (kind === 'node') inspector.append(indexButtonFor('Highlight instance',
              () => loadSourceRow(rowId, endpoint.occurrence_id)));
            if (syncToggle.checked) revealSource(endpoint, false);
          }
        });
        testGraphObserver = new MutationObserver(paint);
        testGraphObserver.observe(surface, {childList:true, subtree:true}); paint();
      } catch (error) {
        if (generation === networkGeneration) {
          destroyTestGraph(); networkStatus.textContent = 'Source row graph unavailable: ' + error.message;
        }
      }
    }
    async function loadMatchGraph(kind, patternId, matchOffset = 0, page = 0) {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading source match…';
      try {
        const data = await fetchJson(root.dataset.testMatchGraphUrl, {
          source:initial.source, column_id:select.value, rules:networkRules,
          kind, pattern_id:patternId, match_offset:matchOffset, page
        });
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-match-graph@1' || data.graph_id !== networkId)
          throw Error('Network identity changed. Rebuild the network.');
        networkStatus.textContent = `Match ${matchOffset + 1} of ${data.match_count} · source row ${data.row_number} · ` +
          `${data.matched_nodes} matching instances · ${data.matched_edges} matching relationships`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Select matrix cell', () => revealSource({
          row_id:data.row_id, row_number:data.row_number})));
        nav.append(indexButtonFor('Network graph', () => loadTestGraph()),
          indexButtonFor('Pattern members', () => (kind === 'subtree' || kind === 'sequence')
            ? loadPatterns(kind + '_members', 0, patternId) : loadMotifs(kind + '_members', 0, patternId)));
        if (matchOffset > 0) nav.append(indexButtonFor('Previous match', () => loadMatchGraph(kind, patternId, matchOffset - 1)));
        if (matchOffset + 1 < data.match_count) nav.append(indexButtonFor('Next match', () => loadMatchGraph(kind, patternId, matchOffset + 1)));
        if (data.match_count > 1) {
          const label = document.createElement('label'); label.textContent = 'Match ';
          const input = document.createElement('input'); input.type = 'number'; input.min = '1';
          input.max = String(data.match_count); input.value = String(matchOffset + 1); label.append(input);
          nav.append(label, indexButtonFor('Go to match', () => {
            const n = Number(input.value);
            if (Number.isInteger(n) && n >= 1 && n <= data.match_count) loadMatchGraph(kind, patternId, n - 1);
            else networkStatus.textContent = `Choose a match from 1 to ${data.match_count}.`;
          }));
        }
        if (data.page_count > 1) {
          if (page > 0) nav.append(indexButtonFor('Previous row page', () => loadMatchGraph(kind, patternId, matchOffset, page - 1)));
          if (page + 1 < data.page_count) nav.append(indexButtonFor('Next row page', () => loadMatchGraph(kind, patternId, matchOffset, page + 1)));
          const label = document.createElement('label'); label.textContent = 'Row graph page ';
          const input = document.createElement('input'); input.type = 'number'; input.min = '1';
          input.max = String(data.page_count); input.value = String(page + 1); label.append(input);
          nav.append(label, indexButtonFor('Go', () => {
            const n = Number(input.value);
            if (Number.isInteger(n) && n >= 1 && n <= data.page_count) loadMatchGraph(kind, patternId, matchOffset, n - 1);
            else networkStatus.textContent = `Choose a page from 1 to ${data.page_count}.`;
          }));
        }
        networkResults.append(nav);
        const note = document.createElement('p');
        note.textContent = 'Gold instances and orange links belong to this exact source match. Gray items are other selected relationships in the same row.' +
          (data.page_count > 1 ? ` Row graph page ${page + 1} of ${data.page_count}; matching links are shown first.` : '');
        const surface = document.createElement('div'); surface.className = 'ml-stn-match';
        const inspector = document.createElement('div'); inspector.setAttribute('role', 'status');
        inspector.textContent = 'Select an instance or relationship to inspect its source position.';
        const controls = document.createElement('div');
        controls.append(indexButtonFor('Fit graph', () => testGraphViewer?.fit()),
          indexButtonFor('Zoom in', () => testGraphViewer?.zoom(1.25)),
          indexButtonFor('Zoom out', () => testGraphViewer?.zoom(0.8)));
        networkResults.append(note, controls, surface, inspector);
        const paint = () => {
          for (const el of surface.querySelectorAll('[data-node-id]')) {
            const item = data.inspector.nodes[el.getAttribute('data-node-id')];
            if (item) el.style.setProperty('--ml-stn-match-fill', item.matched ? '#f9c761' : '#e9edf2');
          }
          for (const el of surface.querySelectorAll('[data-edge-id]')) {
            const item = data.inspector.edges[el.getAttribute('data-edge-id')];
            if (item) {
              el.style.setProperty('--ml-stn-match-stroke', item.matched ? '#c36512' : '#9aaabd');
              el.style.setProperty('--ml-stn-match-width', item.matched ? '4px' : '1.5px');
            }
          }
        };
        const module = await import(root.dataset.sharedGraphUrl);
        if (generation !== networkGeneration) return;
        module.validateInteractiveGraphView(data.view);
        let inspectRequest = 0;
        testGraphViewer = module.mountInteractiveGraph(surface, data.view, {
          onSelect: ({kind: selectedKind, id, source_revision}) => {
            if (generation !== networkGeneration || source_revision !== networkId) return;
            const item = data.inspector[selectedKind === 'node' ? 'nodes' : 'edges'][id];
            if (!item) return;
            const endpoints = selectedKind === 'node' ? [item] : [item.source, item.target];
            if (syncToggle.checked) revealSource(endpoints[0], false);
            inspector.replaceChildren(document.createTextNode((item.matched ? 'Match' : 'Context') + ' · ' +
              endpoints.map(n => networkLabel(n.id_text, n.id_text_truncated) + ' ' + pointer(n.path)).join(' → ') + ' '));
            inspector.append(indexButtonFor('Select in matrix', () => revealSource(endpoints[0])));
            for (const endpoint of endpoints) inspector.append(indexButtonFor('Inspect ' + networkLabel(endpoint.id_text, endpoint.id_text_truncated), async () => {
              const request = ++inspectRequest;
              try {
                const detail = await fetchJson(root.dataset.testIdentityUrl, {
                  source:initial.source, column_id:select.value, mode:'inspect',
                  row_id:endpoint.row_id, path:endpoint.path, occurrence_id:endpoint.occurrence_id
                });
                if (generation !== networkGeneration || request !== inspectRequest) return;
                const pre = document.createElement('pre'); pre.textContent = detail.instance_json; inspector.append(pre);
              } catch (error) { if (generation === networkGeneration && request === inspectRequest) inspector.append(error.message); }
            }));
          }
        });
        testGraphObserver = new MutationObserver(paint);
        testGraphObserver.observe(surface, {childList:true, subtree:true});
        paint();
      } catch (error) {
        if (generation === networkGeneration) {
          destroyTestGraph(); networkStatus.textContent = 'Match graph unavailable: ' + error.message;
        }
      }
    }
    async function loadTestGraph(page = 0, metric = 'occurrence_count') {
      leaveSourceRow();
      destroyTestGraph();
      const generation = ++networkGeneration;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading network graph…';
      try {
        const data = await fetchJson(root.dataset.testGraphUrl, {
          source:initial.source, column_id:select.value, rules:networkRules, page
        });
        if (generation !== networkGeneration) return;
        if (data.schema !== 'ml-lab.structured-test-graph-view@1' || (networkId && data.graph_id !== networkId))
          throw Error('Network identity changed. Rebuild the network.');
        networkId = data.graph_id;
        const s = data.summary;
        networkStatus.textContent = `${s.types} types · ${s.directed_edges} directed edges · ` +
          `${s.edge_occurrences} edge occurrences · ${s.weak_components} components`;
        const nav = document.createElement('div');
        nav.append(indexButtonFor('Network lists', () => loadNetwork('components')),
          indexButtonFor('Frequency statistics', () => loadStatistics()));
        if (root.dataset.testCheckpointUrl) nav.append(indexButtonFor('Checkpoints', () => loadTestCheckpoints()));
        if (page > 0) nav.append(indexButtonFor('Previous graph page', () => loadTestGraph(page - 1, metric)));
        if (page + 1 < data.page_count) nav.append(indexButtonFor('Next graph page', () => loadTestGraph(page + 1, metric)));
        if (data.page_count > 1) {
          const pageLabel = document.createElement('label'); pageLabel.textContent = 'Graph page ';
          const pageInput = document.createElement('input'); pageInput.type = 'number';
          pageInput.min = '1'; pageInput.max = String(data.page_count); pageInput.value = String(page + 1);
          pageLabel.append(pageInput);
          nav.append(pageLabel, indexButtonFor('Go', () => {
            const requested = Number(pageInput.value);
            if (Number.isInteger(requested) && requested >= 1 && requested <= data.page_count)
              loadTestGraph(requested - 1, metric);
            else networkStatus.textContent = `Choose a page from 1 to ${data.page_count}.`;
          }));
        }
        networkResults.append(nav);
        const coverage = document.createElement('p');
        coverage.textContent = data.exhaustive ? 'Complete network'
          : `Graph page ${page + 1} of ${data.page_count} · ${data.view.nodes.length} types and ` +
            `${data.view.edges.length} edges on this page. Edges appear once across pages; types can repeat.`;
        networkResults.append(coverage);
        const controls = document.createElement('div');
        const metricSelect = document.createElement('select');
        for (const [value, text] of [['occurrence_count', 'Occurrence count'], ['record_count', 'Source row count']]) {
          const option = document.createElement('option'); option.value = value; option.textContent = text;
          metricSelect.append(option);
        }
        metricSelect.value = metric;
        const label = document.createElement('label'); label.textContent = 'Frequency indicator '; label.append(metricSelect);
        const legend = document.createElement('p');
        controls.append(label, indexButtonFor('Fit graph', () => testGraphViewer?.fit()),
          indexButtonFor('Zoom in', () => testGraphViewer?.zoom(1.25)),
          indexButtonFor('Zoom out', () => testGraphViewer?.zoom(0.8)));
        const surface = document.createElement('div'); surface.className = 'ml-stn-graph';
        const inspector = document.createElement('div'); inspector.setAttribute('role', 'status');
        inspector.textContent = 'Select a type or edge to inspect its counts.';
        networkResults.append(controls, legend, surface, inspector);
        const paint = () => {
          for (const el of surface.querySelectorAll('[data-node-id]')) {
            const item = data.inspector.nodes[el.getAttribute('data-node-id')];
            if (!item) continue;
            const ratio = Math.sqrt(item[metric] / (data.maxima.nodes[metric] || 1));
            const light = [239, 246, 255], dark = [64, 145, 215];
            const color = light.map((v, i) => Math.round(v + (dark[i] - v) * ratio));
            el.style.setProperty('--ml-stn-frequency-fill', `rgb(${color.join(',')})`);
          }
          for (const el of surface.querySelectorAll('[data-edge-id]')) {
            const item = data.inspector.edges[el.getAttribute('data-edge-id')];
            if (!item) continue;
            const ratio = Math.sqrt(item[metric] / (data.maxima.edges[metric] || 1));
            el.style.setProperty('--ml-stn-frequency-width', (1.5 + 5 * ratio) + 'px');
          }
          legend.textContent = `Darker types and thicker edges indicate higher ${metric === 'occurrence_count' ? 'occurrence counts' : 'source row counts'}. ` +
            `Scale uses whole-network maxima: types ${data.maxima.nodes[metric]}, edges ${data.maxima.edges[metric]}.`;
        };
        metricSelect.addEventListener('change', () => { metric = metricSelect.value; paint(); });
        paint();
        const module = await import(root.dataset.sharedGraphUrl);
        if (generation !== networkGeneration) return;
        module.validateInteractiveGraphView(data.view);
        testGraphViewer = module.mountInteractiveGraph(surface, data.view, {
          onSelect: ({kind, id, source_revision}) => {
            if (source_revision !== networkId || generation !== networkGeneration) return;
            const item = data.inspector[kind === 'node' ? 'nodes' : 'edges'][id];
            if (!item) return;
            const name = kind === 'node' ? networkLabel(item.id_text, item.id_text_truncated)
              : networkLabel(item.source_label, item.source_label_truncated) + ' → ' +
                networkLabel(item.target_label, item.target_label_truncated) + ' · ' + relationshipLabel(item);
            inspector.replaceChildren(document.createTextNode(
              name + ` · ${item.occurrence_count} occurrences · ${item.record_count} source rows `));
            inspector.append(kind === 'node'
              ? indexButtonFor('Attribute profile', () => loadAttributes('attributes', 0, id))
              : indexButtonFor('Trace edge occurrences', () => loadNetwork('edge_occurrences', 0, null, id)));
            if (kind === 'node') inspector.append(indexButtonFor('Source occurrences',
              () => loadAttributes('occurrences', 0, id)));
          }
        });
        // The shared viewer redraws SVG on navigation. Reapply presentation
        // variables to the new elements without observing attribute changes.
        testGraphObserver = new MutationObserver(paint);
        testGraphObserver.observe(surface, {childList:true, subtree:true});
        paint();
      } catch (error) {
        if (generation === networkGeneration) {
          destroyTestGraph();
          networkStatus.textContent = 'Graph unavailable: ' + error.message;
        }
      }
    }
    async function checkpointRequest(body) {
      const data = await fetchJson(root.dataset.testCheckpointUrl, body);
      if (data.schema !== 'ml-lab.structured-test-checkpoint-response@1') throw Error('Unexpected checkpoint response');
      return data;
    }
    async function loadTestCheckpoints(message = '') {
      leaveSourceRow(); destroyTestGraph();
      const generation = ++networkGeneration;
      const columnId = select.value, rules = networkRules;
      networkResults.replaceChildren(); networkStatus.textContent = 'Reading checkpoints…';
      try {
        const data = await checkpointRequest({mode:'list', source:initial.source, column_id:columnId});
        if (generation !== networkGeneration) return;
        networkStatus.textContent = message || 'Choose a checkpoint to restore or use as the parent of a new checkpoint.';
        const parent = document.createElement('select');
        const rootOption = document.createElement('option'); rootOption.value = ''; rootOption.textContent = 'New root';
        parent.append(rootOption);
        for (const item of data.checkpoints) {
          const option = document.createElement('option'); option.value = item.id;
          option.textContent = item.label + ' · ' + item.id.slice(0, 8) +
            (item.parent_id ? ' · parent ' + item.parent_id.slice(0, 8) : ' · root');
          parent.append(option);
        }
        parent.value = data.checkpoints.some(item => item.id === activeTestCheckpoint) ? activeTestCheckpoint : '';
        const parentLabel = document.createElement('label'); parentLabel.textContent = 'Checkpoint / branch parent '; parentLabel.append(parent);
        const name = document.createElement('input'); name.type = 'text'; name.maxLength = 200;
        name.placeholder = 'Checkpoint name';
        const nameLabel = document.createElement('label'); nameLabel.textContent = 'New checkpoint name '; nameLabel.append(name);
        const restore = indexButtonFor('Restore selected', () => { if (parent.value) restoreTestCheckpoint(parent.value); });
        restore.disabled = !parent.value;
        parent.addEventListener('change', () => { restore.disabled = !parent.value; });
        const save = indexButtonFor('Save checkpoint', async () => {
          if (!name.value.trim()) { networkStatus.textContent = 'Enter a checkpoint name.'; return; }
          const parentId = parent.value || null;
          save.disabled = true; networkStatus.textContent = 'Saving checkpoint…';
          try {
            const saved = await checkpointRequest({mode:'save', source:initial.source, column_id:columnId,
              rules, parent_id:parentId, label:name.value.trim()});
            if (generation !== networkGeneration) return;
            activeTestCheckpoint = saved.checkpoint.id;
            await loadTestCheckpoints('Checkpoint saved. The source matrix is unchanged.');
          } catch (error) {
            if (generation === networkGeneration) { networkStatus.textContent = error.message; save.disabled = false; }
          }
        });
        const controls = document.createElement('div');
        controls.append(parentLabel, restore, nameLabel, save,
          indexButtonFor('Network graph', () => loadTestGraph()));
        networkResults.append(controls);
      } catch (error) { if (generation === networkGeneration) networkStatus.textContent = error.message; }
    }
    async function restoreTestCheckpoint(id) {
      leaveSourceRow(); destroyTestGraph();
      const generation = ++networkGeneration;
      networkStatus.textContent = 'Verifying and restoring checkpoint…';
      try {
        const data = await checkpointRequest({mode:'restore', source:initial.source, checkpoint_id:id});
        if (generation !== networkGeneration) return;
        const doc = data.checkpoint;
        if (![...select.options].some(option => option.value === doc.column_id)) throw Error('Checkpoint column is unavailable.');
        select.value = doc.column_id; select.dispatchEvent(new Event('change'));
        const choosing = chooseRelationships(doc.rules);
        const restoreGeneration = networkGeneration;
        await choosing;
        if (restoreGeneration !== networkGeneration || select.value !== doc.column_id) return;
        if (JSON.stringify(selectedRules.map(r => JSON.stringify(r)).sort()) !==
            JSON.stringify(doc.rules.map(r => JSON.stringify(r)).sort())) throw Error('Checkpoint rules are no longer available.');
        networkRules = doc.rules.map(rule => ({...rule})); networkId = doc.graph_id; activeTestCheckpoint = id;
        await loadTestGraph();
      } catch (error) { networkStatus.textContent = error.message; }
    }
    networkBuild.addEventListener('click', () => {
      networkGeneration++; networkId = null; networkRules = selectedRules.map(rule => ({...rule}));
      if (root.dataset.testGraphUrl) loadTestGraph();
      else loadNetwork();
    });
    relationshipButton.addEventListener('click', () => { if (select.value) chooseRelationships(); });
    relationshipPreview.addEventListener('click', () => { if (selectedRules.length) previewRelationships(); });
    relationshipPreview.disabled = true;
    root.before(panel);
    let generation = 0, report = null;
    function controls(busy = false) {
      preview.disabled = busy || !select.value;
      indexButton.disabled = !select.value;
      relationshipButton.disabled = !select.value;
      previous.disabled = busy || report?.previous_offset == null;
      next.disabled = busy || report?.next_offset == null;
    }
    const names = {empty_list:'Empty list', list_of_objects:'List of objects',
      mixed_list:'Mixed list', not_list:'JSON is not a list', invalid_json:'Invalid JSON',
      parse_resource_error:'Parser resource limit', empty_cell:'Empty cell', source_null:'Null source cell',
      unsupported_value:'Unsupported cell value', absent_cell:'Absent cell'};
    function render(data) {
      results.replaceChildren();
      const table = document.createElement('table'); table.className = 'matrix-table';
      const head = document.createElement('thead'), header = document.createElement('tr');
      for (const title of ['Source row','Cell status','Entries','With @ID','@ID preview','Inspect']) {
        const th = document.createElement('th'); th.textContent = title; header.append(th);
      }
      head.append(header); table.append(head);
      const body = document.createElement('tbody');
      for (const row of data.rows) {
        const tr = document.createElement('tr');
        for (const value of [row.row_number, names[row.status] || row.status, row.entry_count ?? '—',
          row.identified_count ?? '—', row.ids.map(id => id.text + (id.truncated ? '…' : '')).join(', ')
            + (row.ids_truncated ? ' (first 8 entries)' : '')]) {
          const td = document.createElement('td'); td.textContent = String(value); tr.append(td);
        }
        const td = document.createElement('td');
        if (viewer && ['list_of_objects','mixed_list','empty_list'].includes(row.status)) {
          const inspect = button('Inspect cell');
          inspect.addEventListener('click', () => viewer.inspect({
            source:data.source, row_id:row.row_id, column_id:data.column.id
          }));
          td.append(inspect);
        }
        tr.append(td); body.append(tr);
      }
      table.append(body); results.append(table);
    }
    async function load(offset) {
      const request = ++generation;
      controls(true); status.textContent = 'Reading source column…';
      try {
        const data = await fetchJson(root.dataset.testColumnUrl, {
          source:initial.source, column_id:select.value, offset, limit:10
        });
        if (request !== generation) return;
        if (data.schema !== 'ml-lab.structured-test-column-preview@1') throw Error('Unexpected preview response');
        report = data; render(data);
        status.textContent = data.total_rows
          ? `Rows ${data.offset + 1}–${data.offset + data.rows.length} of ${data.total_rows}`
          : 'The source has no rows.';
      } catch (error) {
        if (request !== generation) return;
        report = null; results.replaceChildren(); status.textContent = error.message;
      } finally { if (request === generation) controls(); }
    }
    select.addEventListener('change', () => {
      generation++; indexGeneration++; report = null; activeTestCheckpoint = null;
      results.replaceChildren(); status.textContent = '';
      indexResults.replaceChildren(); indexStatus.textContent = '';
      relationshipGeneration++; selectedRules = []; resetNetwork(); relationshipOptions.replaceChildren();
      relationshipResults.replaceChildren(); relationshipStatus.textContent = ''; relationshipPreview.disabled = true;
      controls();
    });
    preview.addEventListener('click', () => load(0));
    previous.addEventListener('click', () => { if (report?.previous_offset != null) load(report.previous_offset); });
    next.addEventListener('click', () => { if (report?.next_offset != null) load(report.next_offset); });
    controls();
    if (root.dataset.testRestoreId && root.dataset.testCheckpointUrl) restoreTestCheckpoint(root.dataset.testRestoreId);
  }
  const browserRoot = document.getElementById('hierarchical-matrix-browser');
  const viewerModule = browserRoot && root.dataset.sharedViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedViewerUrl) : Promise.resolve(null);
  const childModule = browserRoot && root.dataset.sharedChildViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedChildViewerUrl) : Promise.resolve(null);
  const projectionModule = browserRoot && root.dataset.sharedProjectionViewerUrl && root.dataset.hierarchyUrl
    ? import(root.dataset.sharedProjectionViewerUrl) : Promise.resolve(null);
  Promise.all([import(root.dataset.sharedWorkbenchUrl), viewerModule, childModule, projectionModule,
               fetchJson(root.dataset.workbenchUrl), import(root.dataset.selectionBridgeUrl)])
    .then(([shared, browser, childBrowser, projectionBrowser, initial, selectionModule]) => {
      const bridge = selectionModule.createTestSelectionBridge(root, initial,
        request => fetchJson(root.dataset.workbenchUrl, request));
      let detachedViewer = null;
      let detachedPanel = null;
      let childViewer = null;
      let childCellViewer = null;
      let projectionViewer = null;
      let projectionCellViewer = null;
      let publishedCellViewer = null;
      const savedPanel=document.createElement('section');savedPanel.className='panel';
      savedPanel.setAttribute('aria-label','Saved hierarchical DataMatrices');
      const savedHeading=document.createElement('h3');savedHeading.textContent='Saved hierarchical DataMatrices';
      const refreshSavedButton=document.createElement('button');refreshSavedButton.type='button';
      refreshSavedButton.textContent='Load saved hierarchies';
      const savedList=document.createElement('div');
      savedPanel.append(savedHeading,refreshSavedButton,savedList);
      browserRoot.insertAdjacentElement('afterend',savedPanel);
      const openDetachedArtifact = async artifact => {
        if(detachedViewer){detachedViewer.destroy();detachedViewer=null;}
        if(childViewer){childViewer.destroy();childViewer=null;}
        if(childCellViewer){childCellViewer.destroy();childCellViewer=null;}
        if(projectionViewer){projectionViewer.destroy();projectionViewer=null;}
        if(projectionCellViewer){projectionCellViewer.destroy();projectionCellViewer=null;}
        if(publishedCellViewer){publishedCellViewer.destroy();publishedCellViewer=null;}
        if(detachedPanel)detachedPanel.remove();
        detachedPanel = document.createElement('section');
        detachedPanel.className='panel hdm-detached-artifact';
        detachedPanel.setAttribute('aria-label','Detached subtree artifact');
        const title=document.createElement('h3');title.textContent='Detached subtree artifact (not saved)';
        const note=document.createElement('p');
        note.textContent='Detached artifacts remain read-only until explicitly saved to this project. Nested values and source provenance are preserved.';
        const choices=document.createElement('div');choices.className='hdm-viewer-tabs';
        const publication=document.createElement('div');publication.className='hdm-viewer-tabs';
        const saveStatus=document.createElement('p');saveStatus.setAttribute('role','status');
        let selectedRoot=0;
        const fmtLabel=document.createElement('label');fmtLabel.textContent='Additional flat export: ';
        const fmt=document.createElement('select');
        [['','Typed bundle only'],['csv','CSV (nested values as JSON)'],['tsv','TSV (nested values as JSON)']].forEach(([value,title])=>{
          const option=document.createElement('option');option.value=value;option.textContent=title;fmt.append(option);
        });fmtLabel.append(fmt);
        publication.append(fmtLabel);
        const save=async kind=>{
          if(!root.dataset.hierarchyPublishUrl)throw Error('Project publication endpoint unavailable');
          let plan=null;
          if(kind==='projection'){
            plan=projectionViewer?.getState()?.plan;
            if(!plan)throw Error('Preview or materialize a projection before saving it.');
          }
          const receipt=await fetchJson(root.dataset.hierarchyPublishUrl,{
            artifact,kind,root_index:kind==='child'?selectedRoot:null,plan,
            companion_format:fmt.value||null,nested:fmt.value?'json':'reject',
          });
          if(receipt.schema!=='ml-lab.hierarchical-publication-receipt@1'||!receipt.open_url)
            throw Error('Unexpected hierarchical publication receipt');
          saveStatus.replaceChildren();
          const message=document.createElement('span');
          message.textContent=`Saved ${kind} in the active project (${receipt.rows??'structured'} records). `;
          const reopen=document.createElement('button');reopen.type='button';reopen.textContent='Reopen saved hierarchy';
          reopen.addEventListener('click',async()=>{
            try{await openSavedHierarchy(receipt.open_url);}catch(err){saveStatus.textContent=err.message;}
          });saveStatus.append(message,reopen);
        };
        const saveButton=(label,kind)=>{
          const button=document.createElement('button');button.type='button';button.textContent=label;
          button.addEventListener('click',async()=>{
            button.disabled=true;saveStatus.textContent='Saving derived hierarchy to project…';
            try{await save(kind);}catch(err){saveStatus.textContent=err.message;}
            finally{button.disabled=false;}
          });publication.append(button);
        };
        saveButton('Save extracted hierarchy','extraction');
        saveButton('Save child DataMatrix','child');
        saveButton('Save selected projection','projection');
        const detachedRoot=document.createElement('div');
        const childRoot=document.createElement('section');
        childRoot.setAttribute('aria-label','Child DataMatrix');
        const childBrowserRoot=document.createElement('section');
        childBrowserRoot.setAttribute('aria-label','Nested child cell browser');
        const projectionRoot=document.createElement('section');
        projectionRoot.setAttribute('aria-label','Subtree projection');
        const projectionBrowserRoot=document.createElement('section');
        projectionBrowserRoot.setAttribute('aria-label','Projected cell browser');
        detachedPanel.append(title,note,choices,publication,saveStatus,detachedRoot,childRoot,childBrowserRoot,projectionRoot,projectionBrowserRoot);
        browserRoot.insertAdjacentElement('afterend',detachedPanel);
        const showRoot=async index=>{
          selectedRoot=index;
          if(detachedViewer)detachedViewer.destroy();
          if(childViewer){childViewer.destroy();childViewer=null;}
          if(childCellViewer){childCellViewer.destroy();childCellViewer=null;}
          if(projectionViewer){projectionViewer.destroy();projectionViewer=null;}
          if(projectionCellViewer){projectionCellViewer.destroy();projectionCellViewer=null;}
          const browse=request=>fetchJson(root.dataset.hierarchyUrl,{
            mode:'detached',artifact,browse:{...request,root_index:index},
          });
          detachedViewer=browser.mountHierarchicalMatrixViewer(detachedRoot,{
            open:browse,children:browse,table:browse,raw:browse,
          });
          await detachedViewer.inspect({source:artifact.derived_source,
            row_id:`extracted-root-${index}`,column_id:'value'});
          if(childBrowser && ['array','object'].includes(artifact.roots[index].kind)){
            childViewer=childBrowser.mountHierarchicalChildMatrixViewer(childRoot,{
              preview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_preview',artifact,root_index:index,offset:request.offset,limit:request.limit}),
              materialize:()=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_materialize',artifact,root_index:index}),
              inspectCell:async selection=>{
                if(childCellViewer)childCellViewer.destroy();
                const cellBrowse=request=>fetchJson(root.dataset.hierarchyUrl,{
                  mode:'child_browse',artifact,root_index:index,
                  row_segment:selection.row_segment,column_key:selection.column_key,browse:request,
                });
                childCellViewer=browser.mountHierarchicalMatrixViewer(childBrowserRoot,{
                  open:cellBrowse,children:cellBrowse,table:cellBrowse,raw:cellBrowse,
                });
                await childCellViewer.inspect({source:selection.source,
                  row_id:selection.row_id,column_id:selection.column_id});
              },
            });
            await childViewer.open({artifact,rootIndex:index});
          }else{childRoot.replaceChildren();childBrowserRoot.replaceChildren();}
          if(projectionBrowser && childBrowser && ['array','object'].includes(artifact.roots[index].kind)){
            projectionViewer=projectionBrowser.mountHierarchicalProjectionViewer(projectionRoot,{
              rootPreview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'child_preview',artifact,root_index:request.rootIndex,
                offset:request.offset,limit:request.limit}),
              preview:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'projection_preview',...request}),
              materialize:request=>fetchJson(root.dataset.hierarchyUrl,{
                mode:'projection_materialize',...request}),
              inspectCell:async selection=>{
                if(projectionCellViewer)projectionCellViewer.destroy();
                const cellBrowse=request=>fetchJson(root.dataset.hierarchyUrl,{
                  mode:'projection_browse',artifact,plan:selection.plan,
                  root_index:selection.root_index,row_segment:selection.row_segment,
                  column_key:selection.column_key,browse:request,
                });
                projectionCellViewer=browser.mountHierarchicalMatrixViewer(projectionBrowserRoot,{
                  open:cellBrowse,children:cellBrowse,table:cellBrowse,raw:cellBrowse,
                });
                await projectionCellViewer.inspect({source:selection.source,
                  row_id:selection.row_id,column_id:selection.column_id});
              },
            });
            await projectionViewer.open({extraction:artifact,rootIndex:index});
          }else{projectionRoot.replaceChildren();projectionBrowserRoot.replaceChildren();}
        };
        for(let index=0;index<artifact.roots.length;index++){
          const choice=document.createElement('button');choice.type='button';
          choice.textContent=`Open ${artifact.roots[index].label} (${index+1}/${artifact.roots.length})`;
          choice.addEventListener('click',()=>{showRoot(index).catch(error=>{note.textContent=error.message;});});
          choices.append(choice);
        }
        await showRoot(0);
      };
      const openSavedHierarchy=async url=>{
        const loaded=await fetchJson(url);
        if(loaded.schema!=='ml-lab.hierarchical-open-published@1'||!loaded.bundle?.extraction)
          throw Error('Invalid published hierarchical artifact');
        const bundle=loaded.bundle;
        await openDetachedArtifact(bundle.extraction);
        if(!bundle.matrix)return;
        const matrix=bundle.matrix;
        const panel=document.createElement('section');panel.className='panel';
        panel.setAttribute('aria-label','Published derived DataMatrix');
        const title=document.createElement('h3');title.textContent=`Published ${bundle.kind} DataMatrix`;
        const subtitle=document.createElement('p');
        subtitle.textContent=`${matrix.row_count} rows · ${matrix.columns.length} columns · original order preserved · read-only`;
        const tableRoot=document.createElement('div'),cellRoot=document.createElement('section');
        panel.append(title,subtitle,tableRoot,cellRoot);detachedPanel.append(panel);
        let offset=0;const pageSize=40;
        const render=()=>{
          const table=document.createElement('table');const head=document.createElement('thead');
          const header=document.createElement('tr');
          const h=document.createElement('th');h.textContent='Record';header.append(h);
          for(const column of matrix.columns){const h=document.createElement('th');h.textContent=column.title;header.append(h);}
          head.append(header);table.append(head);
          const body=document.createElement('tbody');
          for(const row of matrix.rows.slice(offset,offset+pageSize)){
            const tr=document.createElement('tr');const index=document.createElement('th');
            index.textContent=row.label;tr.append(index);
            for(const column of matrix.columns){
              const cell=row.cells[column.id],td=document.createElement('td');
              if(cell.state==='absent')td.textContent='— (absent)';
              else if(cell.kind==='null')td.textContent='null';
              else if(cell.kind==='array'||cell.kind==='object')td.textContent=`${cell.kind} · `;
              else if(cell.kind==='string'){
                try{td.textContent=JSON.parse(cell.json_text);}catch{td.textContent=cell.json_text;}
              }else td.textContent=cell.json_text;
              if(cell.state==='present'){
                const inspect=document.createElement('button');inspect.type='button';inspect.textContent='Inspect';
                inspect.addEventListener('click',async()=>{
                  try{
                    if(publishedCellViewer){publishedCellViewer.destroy();publishedCellViewer=null;}
                    const operation=bundle.kind==='projection'?'projection_browse':'child_browse';
                    const request=inner=>fetchJson(url,{
                      mode:operation,root_index:bundle.kind==='child'?bundle.root_index:row.root_index,
                      row_segment:row.segment,column_key:column.key,browse:inner,
                    });
                    publishedCellViewer=browser.mountHierarchicalMatrixViewer(cellRoot,{
                      open:request,children:request,table:request,raw:request,
                    });
                    await publishedCellViewer.inspect({source:matrix.source,row_id:row.id,column_id:column.id});
                  }catch(err){subtitle.textContent=err.message;}
                });td.append(inspect);
              }tr.append(td);
            }body.append(tr);
          }table.append(body);
          const nav=document.createElement('div');nav.className='hdm-viewer-tabs';
          const prev=document.createElement('button');prev.type='button';prev.textContent='Previous';
          prev.disabled=offset===0;prev.onclick=()=>{offset=Math.max(0,offset-pageSize);render();};
          const next=document.createElement('button');next.type='button';next.textContent='Next';
          next.disabled=offset+pageSize>=matrix.rows.length;
          next.onclick=()=>{offset+=pageSize;render();};
          const range=document.createElement('span');range.textContent=`${offset+1}–${Math.min(offset+pageSize,matrix.rows.length)} of ${matrix.rows.length}`;
          nav.append(prev,range,next);tableRoot.replaceChildren(table,nav);
        };render();
      };
      refreshSavedButton.addEventListener('click',async()=>{
        if(!root.dataset.hierarchyInventoryUrl){savedList.textContent='Project inventory unavailable';return;}
        refreshSavedButton.disabled=true;savedList.textContent='Reading project-local hierarchies…';
        try{
          const report=await fetchJson(root.dataset.hierarchyInventoryUrl);
          if(report.schema!=='ml-lab.hierarchical-publication-inventory@1')throw Error('Invalid inventory response');
          savedList.replaceChildren();
          if(!report.items.length)savedList.textContent='No published hierarchical DataMatrices in this project.';
          for(const item of report.items){
            const entry=document.createElement('div');
            if(item.status!=='verified')entry.textContent=`Invalid publication: ${item.error}`;
            else{
              const open=document.createElement('button');open.type='button';
              open.textContent=`Open ${item.kind} · ${item.rows??'structured'} records`;
              open.addEventListener('click',()=>openSavedHierarchy(item.open_url).catch(err=>{entry.textContent=err.message;}));
              entry.append(open);
            }savedList.append(entry);
          }
        }catch(err){savedList.textContent=err.message;}
        finally{refreshSavedButton.disabled=false;}
      });
      const viewer = browser ? browser.mountHierarchicalMatrixViewer(browserRoot, {
        open: request => fetchJson(root.dataset.hierarchyUrl, request),
        children: request => fetchJson(root.dataset.hierarchyUrl, request),
        table: request => fetchJson(root.dataset.hierarchyUrl, request),
        raw: request => fetchJson(root.dataset.hierarchyUrl, request),
        previewSelection: request => fetchJson(root.dataset.hierarchyUrl, request),
        extractSelection: request => fetchJson(root.dataset.hierarchyUrl, request),
        onExtracted: openDetachedArtifact,
      }) : null;
      mountTestColumnPreview(initial, viewer, bridge);
      const matrixWorkbench = shared.mountMatrixWorkbench(root, {
      source:initial.source, initialPreview:initial,
      preview:request=>bridge.preview(request),
      finalize:request=>fetchJson(root.dataset.finalizeUrl, request),
      register:root.dataset.registerUrl ? async request=>{
        const result=await fetchJson(root.dataset.registerUrl, request);
        if(result.schema!=='ml-lab.matrix-registration@1') throw Error('Invalid registration response');
        const message=`Saved ${result.rows} observations as a new project dataset. `+(result.workbench_activated
          ? 'The saved dataset is active.' : 'The saved dataset was not activated. '+(result.workbench_activation_error||'Select it explicitly.'));
        return {message,links:[['Open saved dataset',result.source_url],['View provenance',result.provenance_url],
          ['Select saved dataset',result.workbench_dataset_url||result.experiment_url],['Open Feature Profiling',result.workbench_feature_url]]
          .filter(([,url])=>typeof url==='string'&&url.startsWith('/')&&!url.startsWith('//'))};
      } : undefined,
      allowDuration:true,
      onInspect:viewer ? selection=>viewer.inspect(selection) : undefined,
    });
      bridge.attach(matrixWorkbench);
      return matrixWorkbench;
    }).catch(error=>{ root.textContent = `Shared working matrix unavailable: ${error.message}`; });
})();
