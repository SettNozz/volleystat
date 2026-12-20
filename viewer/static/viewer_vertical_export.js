// Export one rally as a ball-following 9:16 clip. The rally select follows the
// video; choosing a rally moves the video there, so both always agree.
const verticalExport = {busy: false, pollMs: 700};

// Last rally that has started by this frame, or the first one before any serve.
function rallyIndexAtFrame(rallies, frame) {
  let index = 0;
  rallies.forEach((rally, i) => { if (rallyStartFrame(rally) <= frame) index = i; });
  return index;
}

function initVerticalExport() {
  const select = document.getElementById('verticalRally');
  select.replaceChildren(...RALLIES.map((rally, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    const seconds = Math.round((rally.end_frame - rally.start_frame) / FPS);
    option.textContent = `Rally ${index + 1} · ${formatTime(rally.start_frame / FPS)} · ${seconds} s`;
    return option;
  }));
  const empty = !RALLIES.length;
  select.disabled = empty;
  document.getElementById('verticalExport').disabled = empty;
  if (empty) {
    setVerticalStatus('No rallies in this result.');
    return;
  }
  select.addEventListener('change', () => {
    seekAndPlay(rallyStartFrame(RALLIES[Number(select.value)]), !vid.paused);
  });
  vid.addEventListener('timeupdate', syncVerticalRally);
  syncVerticalRally();
}

function syncVerticalRally() {
  const select = document.getElementById('verticalRally');
  // Changing the value under an open picker would move the user's choice.
  if (document.activeElement === select && !vid.seeking && vid.paused) return;
  select.value = String(rallyIndexAtFrame(RALLIES, Math.round(vid.currentTime * FPS)));
}

function setVerticalStatus(text, href = null) {
  const status = document.getElementById('verticalStatus');
  const link = document.getElementById('verticalDownload');
  status.textContent = text;
  link.hidden = !href;
  if (href) link.href = href;
}

async function exportVerticalRally() {
  if (verticalExport.busy) return;
  const index = Number(document.getElementById('verticalRally').value);
  const name = `Rally ${index + 1}`;
  const button = document.getElementById('verticalExport');
  const base = '/api/vertical_export/' + encodeURIComponent(JOB_ID);
  verticalExport.busy = true;
  button.disabled = true;
  setVerticalStatus(`${name}: starting…`);
  try {
    // The server indexes the unfiltered rally list.
    let state = await verticalRequest(base, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({rally: RAW_RALLIES.indexOf(RALLIES[index])}),
    });
    while (state.status === 'queued' || state.status === 'running') {
      setVerticalStatus(state.status === 'queued' ? `${name}: queued…`
        : `${name}: rendering ${state.progress}%`);
      await new Promise(resolve => setTimeout(resolve, verticalExport.pollMs));
      state = await verticalRequest(`${base}/${state.id}`);
    }
    if (state.status !== 'done') throw new Error(state.message || 'Export failed');
    setVerticalStatus(`${name}: ready.`, `${base}/${state.id}/file`);
  } catch (error) {
    setVerticalStatus(`${name}: ${error.message}`);
  } finally {
    verticalExport.busy = false;
    button.disabled = false;
  }
}

async function verticalRequest(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Server error ${response.status}`);
  return data;
}
