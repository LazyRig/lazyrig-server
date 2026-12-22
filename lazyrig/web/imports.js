'use strict';

function updateImportProgress(progress,job,label){
  progress.hidden=done(job.status);
  if(progress.hidden)return;
  progress.setAttribute('aria-label',label);
  // Byte counts describe the transfer only. Later phases have no measured total.
  if(job.status==='downloading'&&job.total_bytes>0){
    progress.max=job.total_bytes;
    progress.value=job.bytes||0;
    progress.removeAttribute('title');
  }else{
    progress.removeAttribute('value');
    progress.removeAttribute('max');
    progress.title=label+' · No percentage reported';
  }
}
const downloadCards = new Map();
let olderImports = null, olderCursor = null, historyPending = false, importViewEpoch = 0;
let importStatusConnected = false;
const importPhases = {'queued':'Queued','downloading':'Downloading files','reading-local':'Reading local model files','preparing-runtime':'Preparing conversion runtime','waiting-converter':'Waiting for converter','converting':'Converting to OpenVINO','validating':'Validating export','completed':'Saved','failed':'Failed','cancelled':'Cancelled','interrupted':'Interrupted'};

function importDuration(seconds) {
  seconds = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(seconds / 60);
  if (minutes >= 60) return Math.floor(minutes / 60) + 'h ' + (minutes % 60) + 'm';
  if (!minutes) return seconds + 's';
  return minutes + 'm' + (seconds % 60 ? ' ' + (seconds % 60) + 's' : '');
}

function importFeedback(job) {
  const terminal = done(job.status), activity = job.converter_activity;
  const asOf = terminal ? job.finished_at : job.status_as_of;
  const details = [];
  if (asOf && job.created) details.push('Elapsed ' + importDuration(asOf - job.created));
  if (!terminal && asOf && job.last_log_at) details.push('Last log ' + importDuration(asOf - job.last_log_at) + ' ago');
  let message = '', paused = false;
  if (!terminal && !importStatusConnected) {
    message = 'Live connection lost. Showing the last server update.';
    paused = true;
  } else if (job.status === 'converting') {
    if (activity?.output_files) {
      const mib = activity.output_bytes / (1024 * 1024);
      const size = mib >= 1024 ? (mib / 1024).toFixed(2) + ' GiB' : mib.toFixed(1) + ' MiB';
      details.push(size + ' in ' + activity.output_files + ' export ' + (activity.output_files === 1 ? 'file' : 'files'));
    }
    if (job.compression_pass_finished) details.push('Weight-compression pass completed');
    if (!activity) message = 'Waiting for the first converter reading.';
    else if (asOf - activity.checked_at > 20) {
      message = 'Waiting for a current converter reading.';
      paused = true;
    } else if (activity.signal === 'quiet' && activity.idle_seconds >= 60) {
      message = 'No converter activity for ' + importDuration(activity.idle_seconds) +
        '. Stops after ' + importDuration(activity.idle_limit_seconds) + ' idle.';
      paused = true;
    } else if (activity.signal === 'files') {
      message = 'Export files changed' + (activity.last_file ? ' · ' + activity.last_file : '');
    } else {
      message = ({cpu:'Converter using CPU', io:'Converter reading or writing data', log:'Converter reporting activity',
        finishing:'Exporter finished writing. Closing the process before validation.',
        unavailable:'Converter running. Process counters unavailable.'})[activity.signal] || 'Converter running';
    }
  }
  return {message, timing: details.join(' · '), paused};
}

function bindDownloadLog(details) {
  const log = details.querySelector('.conversion-log');
  let latest = [], previous = [];

  function render(forceFollow) {
    const follow = forceFollow || log.scrollHeight - log.clientHeight - log.scrollTop <= 1;
    // Polls return the latest 120 lines. Reuse the suffix still present in the next window.
    let overlap = Math.min(previous.length, latest.length);
    while (overlap && !latest.slice(0, overlap).every((line, i) => line === previous[previous.length - overlap + i])) overlap--;
    if (overlap === previous.length && overlap === latest.length) {
      if (forceFollow) log.scrollTop = log.scrollHeight;
      return;
    }
    const nodes = Array.from(log.children);
    const expired = nodes.slice(0, nodes.length - overlap);
    let anchor, anchorTop;
    if (expired.length && !follow) {
      const box = log.getBoundingClientRect();
      // Keep even expired lines that the user is reading. Only the visible lines
      // and the latest server window need to remain in memory.
      const visible = new Set(nodes.filter(node => {
        const line = node.getBoundingClientRect();
        return line.bottom > box.top && line.top < box.bottom;
      }));
      [anchor] = visible;
      anchorTop = anchor?.getBoundingClientRect().top;
      expired.forEach(node => { if (!visible.has(node)) node.remove(); });
    } else {
      expired.forEach(node => node.remove());
    }
    const additions = document.createDocumentFragment();
    for (const line of latest.slice(overlap)) {
      const entry = document.createElement('span');
      entry.textContent = line + '\n';
      additions.append(entry);
    }
    log.append(additions);
    previous = latest;
    if (follow) log.scrollTop = log.scrollHeight;
    else if (anchor) log.scrollTop += anchor.getBoundingClientRect().top - anchorTop;
  }

  const feedback = details.querySelector('[data-log-feedback]');
  let pending = null, terminalLoaded = false;
  async function load() {
    const epoch = importViewEpoch;
    if (pending?.epoch === epoch || terminalLoaded || !details.open || !importStatusConnected || document.hidden || view !== 'downloads') return;
    const ticket = pending = {epoch};
    try {
      const data = await api('/api/downloads/' + details.dataset.downloadLog + '/log', undefined, 12000);
      if (pending !== ticket || epoch !== importViewEpoch || !details.isConnected || !details.open) return;
      latest = data.log;
      render(false);
      terminalLoaded = done(data.status);
      feedback.hidden = true;
    } catch {
      if (pending === ticket && epoch === importViewEpoch && details.open) feedback.hidden = false;
    } finally {
      if (pending === ticket) pending = null;
    }
  }
  details.ontoggle = () => {
    pending = null;
    terminalLoaded = false;
    if (details.open) { render(true); load(); }
  };
  return hasLog => {
    details.hidden = !hasLog;
    if (hasLog) load();
  };
}

function createDownloadCard(job) {
  const row = document.createElement('div');
  row.className = 'panel download-row';
  row.dataset.downloadId = job.id;
  row.innerHTML = `<div class="panel-heading"><h2></h2><span class="status"></span></div>
    <code></code><p data-import-phase></p><progress class="download-progress"></progress>
    <p class="import-signal" data-import-signal hidden></p><p class="import-timing fine" data-import-timing hidden></p>
    <button class="text-button" data-cancel-download>Cancel import</button>
    <p class="fine danger" data-import-error hidden></p><p class="fine danger" data-registration-error hidden></p>
    <p class="fine danger" data-cleanup-error hidden></p>
    <p class="fine danger" data-storage-error hidden></p>
    <details data-download-log hidden><summary>Import log</summary>
      <div class="conversion-log-frame"><pre class="conversion-log" tabindex="0" aria-label="Import log"></pre></div>
      <p class="fine" data-log-feedback role="status" hidden>Could not refresh this log. Retrying…</p>
    </details>
    <p data-registered-model hidden>Registered as <strong></strong>. Open Models and click Load.</p>
    <button class="secondary" data-register-download hidden>Register saved model</button>`;
  const select = selector => row.querySelector(selector);
  select('h2').textContent = job.destination.split(/[\\/]/).pop();
  select('code').textContent = job.destination;
  const cancel = select('[data-cancel-download]'), register = select('[data-register-download]');
  const details = select('[data-download-log]');
  cancel.dataset.cancelDownload = register.dataset.registerDownload = details.dataset.downloadLog = job.id;
  cancel.onclick = async () => {
    try { await api('/api/downloads/' + job.id + '/cancel', {}); await refresh(); }
    catch (error) { toast(error.message); }
  };
  register.onclick = () => openRegister(job.destination);
  const updateLog = bindDownloadLog(details);
  return {row, update(current) {
    const phase = importPhases[current.status] || current.status;
    const badge = select('.status');
    badge.className = 'status ' + current.status;
    badge.textContent = current.status;
    const ratio = current.ratio != null && (current.converted || !done(current.status)) ? 'INT4 ratio ' + current.ratio : '';
    select('[data-import-phase]').textContent = [phase, current.profile, current.converted && 'converted to ' + current.precision.toUpperCase(), ratio].filter(Boolean).join(' · ');
    const progress = select('.download-progress'), feedback = importFeedback(current);
    updateImportProgress(progress, current, phase);
    progress.toggleAttribute('data-paused', feedback.paused);
    const signal = select('[data-import-signal]'), timing = select('[data-import-timing]');
    signal.textContent = feedback.message;
    signal.hidden = !feedback.message;
    signal.classList.toggle('quiet', feedback.paused);
    timing.textContent = feedback.timing;
    timing.hidden = !feedback.timing;
    cancel.hidden = done(current.status);
    for (const [selector, text] of [['[data-import-error]', current.error], ['[data-registration-error]', current.registration_error], ['[data-cleanup-error]', current.cleanup_error], ['[data-storage-error]', current.storage_error]]) {
      const field = select(selector);
      field.textContent = text || '';
      field.hidden = !text;
    }
    select('[data-registered-model]').hidden = !current.model_id;
    select('[data-registered-model] strong').textContent = current.model_id || '';
    register.hidden = current.status !== 'completed' || Boolean(current.model_id);
    updateLog(current.has_log);
  }};
}

function resetImportHistory() {
  importViewEpoch++;
  olderImports = null;
  olderCursor = null;
  historyPending = false;
}

async function loadOlderImports() {
  const cursor = olderImports ? olderCursor : state.download_history_cursor;
  if (!cursor || historyPending) return;
  const epoch = importViewEpoch;
  if (!olderImports) {
    olderImports = new Map(state.downloads.filter(job => done(job.status)).map(job => [job.id, job]));
    olderCursor = cursor;
  }
  historyPending = true;
  renderDownloads();
  try {
    const page = await api('/api/downloads/history?before=' + encodeURIComponent(cursor), undefined, 12000);
    if (epoch !== importViewEpoch) return;
    for (const job of page.downloads) olderImports.set(job.id, job);
    olderCursor = page.download_history_cursor;
  } catch (error) {
    if (epoch === importViewEpoch) toast(error.message);
  } finally {
    if (epoch === importViewEpoch) { historyPending = false; renderDownloads(); }
  }
}

function renderDownloads() {
  const device = $('#download-device'), selected = device.value;
  const signature = JSON.stringify(state.scheduler.devices.map(d => [d.id, d.name, d.support_level, d.detected]));
  if (device.dataset.devices !== signature) {
    device.innerHTML = deviceOptions(selected);
    device.dataset.devices = signature;
  }
  const form = $('#download-form');
  bindMemoryDefault(form, !form.dataset.memoryReady || device.value !== selected);
  form.dataset.memoryReady = 'true';
  device.required = form.elements.memory_gib.required = $('#download-register').checked;
  const list = $('#download-jobs');
  let jobs = state.downloads;
  if (olderImports) {
    for (const job of jobs) if (done(job.status)) olderImports.set(job.id, job);
    const archived = [...olderImports.values()].sort((a, b) =>
      (b.finished_at || b.created) - (a.finished_at || a.created) || b.id.localeCompare(a.id));
    jobs = [...jobs.filter(job => !done(job.status)), ...archived];
  }
  $('#no-imports').hidden = jobs.length > 0;
  $('#import-count').textContent = jobs.length ? jobs.length + (olderImports ? ' shown' : ' recent') : '';
  const more = $('#download-older');
  more.hidden = !(olderImports ? olderCursor : state.download_history_cursor);
  more.disabled = historyPending || !importStatusConnected;
  more.onclick = loadOlderImports;
  const live = new Set(jobs.map(job => job.id));
  for (const [id, card] of downloadCards) {
    if (!live.has(id)) { card.row.remove(); downloadCards.delete(id); }
  }
  jobs.forEach((job, index) => {
    let card = downloadCards.get(job.id);
    if (!card) { card = createDownloadCard(job); downloadCards.set(job.id, card); }
    if (list.children[index] !== card.row) list.insertBefore(card.row, list.children[index] || null);
    card.update(job);
  });
}
