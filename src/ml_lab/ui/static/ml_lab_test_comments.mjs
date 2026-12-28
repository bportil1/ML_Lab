// The graph is a view of explicit child-field counts and candidate group links.
const panel = document.querySelector('[data-comment-graph]');
if (panel) {
  const status = panel.querySelector('[data-comment-graph-status]');
  const surface = panel.querySelector('[data-comment-graph-surface]');
  const selection = panel.querySelector('[data-comment-graph-selection]');
  const picker = panel.querySelector('[data-comment-graph-kind]');
  const views = JSON.parse(panel.querySelector('[data-comment-graph-data]').textContent);
  let viewer, current;
  const show = () => {
    current = views[picker.value];
    viewer?.destroy();
    viewer = null;
    surface.replaceChildren();
    selection.textContent = 'Select a node or edge to inspect its count.';
    if (current.nodes.length > 5000 || current.edges.length > 15000) {
      status.textContent = 'Network exceeds the shared viewer capacity. Download the full report for all records.';
      return;
    }
    try {
      viewer = moduleApi.mountInteractiveGraph(surface, current, {
        onSelect: ({kind, id}) => {
          if (kind === 'node') {
            const metric = current.overlays.nodes[id]?.metrics[0];
            selection.textContent = `${current.labels[id]} · ${metric?.value ?? 'unavailable'} occurrences`;
          } else {
            const edge = current.edge_labels[id];
            if (edge) selection.textContent = `${edge.source} → ${edge.target} · ${edge.occurrence_count} occurrences`;
          }
        },
      });
      viewer.fit();
      status.textContent = `${current.nodes.length} nodes · ${current.edges.length} links. Group links are candidates.`;
    } catch (error) {
      status.textContent = `Graph unavailable: ${error.message}. Full results remain in the report.`;
    }
  };
  let moduleApi;
  try {
    moduleApi = await import(panel.dataset.viewerUrl);
    picker.addEventListener('change', show);
    show();
  } catch (error) {
    status.textContent = 'Shared graph viewer unavailable. Use the tables or download the full report.';
  }
}
