(() => {
  'use strict';
  const root = document.querySelector('[data-job-view]');
  if (!root) return;
  const status = root.querySelector('[data-job-status]');
  const list = root.querySelector('[data-job-list]');
  const follow = root.querySelector('[data-job-follow]');
  let timer, pending = false;
  function node(tag, text) {
    const item = document.createElement(tag);
    item.textContent = text;
    return item;
  }
  function render(data) {
    list.replaceChildren();
    const groups = new Map();
    for (const job of data.jobs) {
      if (!groups.has(job.kind)) {
        const section = document.createElement('section');
        section.append(node('h2', job.kind));
        groups.set(job.kind, section); list.append(section);
      }
      const row = document.createElement('article');
      row.className = 'panel';
      row.append(node('h3', job.job_id + ' · ' + job.status));
      row.append(node('p', job.stage || job.worker_state));
      if (job.total > 0) row.append(node('p', 'Recorded steps / items: ' + job.current + ' / ' + job.total));
      const cpu = job.thread_cpu_seconds == null ? 'unavailable' : job.thread_cpu_seconds.toFixed(2) + 's';
      row.append(node('p', 'Elapsed: ' + job.elapsed_seconds.toFixed(2) + 's · Worker CPU: ' + cpu));
      if (job.error) {
        const error = node('p', job.error); error.setAttribute('role', 'alert'); row.append(error);
      }
      if (job.url) {
        const link = node('a', 'Open job'); link.href = job.url; row.append(link);
      }
      groups.get(job.kind).append(row);
    }
  }
  async function refresh() {
    clearTimeout(timer);
    if (pending || document.hidden) return;
    pending = true;
    let running = false;
    try {
      const response = await fetch(root.dataset.url, {cache:'no-store', credentials:'same-origin'});
      if (!response.ok) throw new Error('Job status unavailable');
      const data = await response.json();
      render(data);
      running = data.jobs.some(job => job.worker_state === 'running');
      status.textContent = data.jobs.length ? data.scope + ' · GPU: ' + data.gpu : 'No workers observed in this instance.';
    } catch (error) { status.textContent = error.message; }
    finally {
      pending = false;
      if (follow.checked && running && !document.hidden) timer = setTimeout(refresh, 3000);
    }
  }
  root.querySelector('[data-job-refresh]').addEventListener('click', refresh);
  follow.addEventListener('change', () => { clearTimeout(timer); if (follow.checked) refresh(); });
  document.addEventListener('visibilitychange', () => {
    clearTimeout(timer);
    if (!document.hidden && follow.checked) refresh();
  });
  refresh();
})();
