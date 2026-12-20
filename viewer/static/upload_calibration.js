const uploadCalibration = (() => {
  const el = id => document.getElementById(id);
  const input = el('videoPath'), panel = el('calibrationEditor');
  const canvas = el('calibrationCanvas'), image = el('calibrationImage');
  const setup = el('calibrationSetup'), mode = el('calibrationMode');
  const status = el('calibrationStatus'), hint = el('calibrationHint');
  const refresh = el('refreshNetFloor');
  const netProfile = el('netProfile');
  const time = el('previewTime'), timeline = el('previewTimeline');
  const lensEnabled = el('lensCorrectionEnabled');
  const lensFov = el('lensFov'), lensBalance = el('lensBalance');
  const lensPreset = el('lensPreset'), lensHyperSmooth = el('lensHyperSmooth');
  const lensSettings = () => {
    if (!lensEnabled?.checked) return null;
    const preset = lensPreset?.value || 'manual';
    const settings = { enabled: true, balance: Number(lensBalance.value) };
    return preset === 'manual'
      ? { ...settings, horizontal_fov_deg: Number(lensFov.value) }
      : { ...settings, preset, hypersmooth: lensHyperSmooth.value || 'unknown' };
  };
  const sameLens = (left, right) => {
    const keys = new Set([...Object.keys(left || {}), ...Object.keys(right || {})]);
    return [...keys].every(key => left?.[key] === right?.[key]);
  };
  const autoSide = el('calibrationAutoSide');
  const stepButtons = [1, 2, 3].map(number => el('calibrationStep' + number));
  const back = el('calibrationBack'), next = el('calibrationNext');
  const presetName = el('calibrationPresetName'), presetStatus = el('calibrationPresetStatus');
  const savePreset = el('saveCalibrationPreset');
  let lastSecond = null;
  let original, edit, anchors, drag, path, pending;
  let setups = [];
  // Workflow: 1 court lines, 2 net tape, 3 check and save.
  let step = 1;
  // The built side is estimated with an assumed `focal` length until the user
  // places one more line across the court: `reference` = { depth, ends }.
  // `court` is the solved floor plane while a side is built automatically.
  let focal = null, lensFocal = null, reference = null, confirmed = false;
  let court = null, unsolved = false;
  let requestNumber = 0;

  function close() {
    ++requestNumber;
    pending = false;
    edit = original = drag = court = null;
    unsolved = false;
    setStep(1);
    setPreviewTime(0);
    panel.hidden = true;
    hideLoupe();
    fullFrame = null;
    refresh.disabled = false;
    status.textContent = '';
  }

  function setPreviewTime(seconds) {
    const value = Math.max(0, Math.min(lastSecond ?? Infinity, seconds));
    time.value = value;
    timeline.value = value;
  }

  function seek(seconds) {
    setPreviewTime(seconds);
    load({ keepEdits: true });
  }

  function setStep(number) {
    step = number;
    drag = null;
    hideLoupe();
    stepButtons.forEach((button, i) => { button.ariaCurrent = i + 1 === step ? 'step' : null; });
    el('calibrationCourtTools').hidden = step !== 1;
    el('calibrationSaveTools').hidden = step !== 3;
    back.disabled = step === 1;
    next.hidden = step === 3;
    next.textContent = step === 1 ? 'Next: net tape' : 'Next: check & save';
    draw();
  }

  const editing = () => step === 1 ? mode.value : step === 2 ? 'net' : 'review';

  // Index of the edge to compute, or null when all four are placed by hand.
  // Corner order differs between calibrations, so sides are read off the image.
  function missingEdge() {
    const middle = (edge, axis) =>
      edit.court_corners[edge][axis] + edit.court_corners[(edge + 1) % 4][axis];
    const far = middle(0, 1) <= middle(2, 1) ? 0 : 2;
    const left = middle(1, 0) <= middle(3, 0) ? 1 : 3;
    return { far, near: 2 - far, left, right: 4 - left }[autoSide.value] ?? null;
  }
  // Fixed while editing: a dragged line must not change which side is which.
  let missing = null;

  // Re-reads the handles from the current outline without moving it.
  function startLines() {
    anchors = courtEdgeAnchors(edit.court_corners, canvas.width, canvas.height);
    missing = missingEdge();
    court = reference = null;
    unsolved = false;
    if (missing === null) return;
    const length = missing % 2 ? 2 * COURT_HALF_L : 2 * COURT_HALF_W;
    const depth = missing % 2 ? 2 * COURT_HALF_W : 2 * COURT_HALF_L;
    const ends = [edit.court_corners[(missing + 1) % 4], edit.court_corners[missing]];
    if (confirmed) {
      reference = { depth, ends: [0.2, 0.8].map(t => ends[0].map((v, i) => v + t * (ends[1][i] - v))) };
      court = solveCourtFromReference(anchors, missing, depth, reference.ends);
    } else {
      focal = fitCourtFocal(anchors, missing, canvas.width, canvas.height,
        [{ x: 0, depth, at: ends[0] }, { x: length, depth, at: ends[1] }]) || typicalFocal();
      court = solveCourtFromThreeSides(anchors, missing, focal, canvas.width, canvas.height);
    }
  }

  // Typical lenses: 80 degrees across, or 110 for a corrected wide image.
  const typicalFocal = () => lensFocal || canvas.width * (edit.lens_correction ? 0.35 : 0.6);

  function buildMissingSide() {
    if (missing === null) {
      edit.court_corners = cornersFromEdgeAnchors(anchors, edit.court_corners);
      confirmed = true;
      return;
    }
    const w = canvas.width, h = canvas.height;
    if (reference) {
      court = solveCourtFromReference(anchors, missing, reference.depth, reference.ends);
    } else {
      court = solveCourtFromThreeSides(anchors, missing, focal, w, h);
      // The assumed lens may not fit these lines; take the nearest one that can.
      for (let i = 1; i <= 60 && !court; i++) {
        for (const factor of [1.04 ** i, 1.04 ** -i]) {
          court = solveCourtFromThreeSides(anchors, missing, focal * factor, w, h);
          if (court) { focal *= factor; break; }
        }
      }
    }
    unsolved = !court;
    if (court) edit.court_corners = court.corners;
  }

  // `start`: 'preset' was confirmed by the user, 'default' may belong to
  // another camera, 'none' is only a placeholder outline.
  let start = 'none';
  function reset() {
    edit = structuredClone(original);
    confirmed = start === 'preset';
    drag = null;
    startLines();
    if (start === 'none' && missing !== null) {
      focal = typicalFocal();
      buildMissingSide();
    }
    draw();
  }

  async function load({ keepEdits = false, setupId = '' } = {}) {
    const selectedPath = input.value.trim();
    if (!selectedPath) {
      status.textContent = 'Enter a video file path first.';
      return;
    }
    const number = ++requestNumber;
    const seconds = Number(time.value);
    pending = true;
    status.textContent = 'Reading preview frame…';
    try {
      const response = await fetch('/api/analysis_calibration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_path: selectedPath, setup_id: setupId,
          seconds,
          lens_correction: lensSettings(),
        }),
      });
      const contentType = response.headers.get('Content-Type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error(response.status === 404 || response.status === 405
          ? 'Preview endpoint is unavailable. Restart the viewer from the updated checkout and reload this page.'
          : `Viewer returned HTTP ${response.status} instead of a preview. Check the viewer server log.`);
      }
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `Preview failed (HTTP ${response.status}).`);
      if (number !== requestNumber) return;
      const w = data.frame_width, h = data.frame_height;
      if (keepEdits && (w !== canvas.width || h !== canvas.height)) {
        throw new Error('Frame size changed. Reopen the calibration preview.');
      }
      canvas.width = w;
      canvas.height = h;
      image.src = data.image;
      loadFullFrame(selectedPath, seconds);
      lastSecond = data.last_second;
      timeline.hidden = !(lastSecond > 0);
      timeline.max = lastSecond ?? 0;
      setPreviewTime(seconds);
      path = selectedPath;
      if (!keepEdits) {
        showSetups(data.setups, setupId);
        presetStatus.textContent = '';
        lensFocal = data.lens_focal_px || null;
        start = !data.court_corners ? 'none' : setupId ? 'preset' : 'default';
        original = {
          frame_width: w, frame_height: h,
          lens_correction: data.lens_correction || null,
          lens_profile_sha256: data.lens_profile_sha256 || null,
          court_corners: data.court_corners ||
            [[w * .2, h * .4], [w * .8, h * .4], [w * .97, h * .94], [w * .03, h * .94]],
          net_tape: data.net_tape.length === 3
            ? [[data.net_tape[0], data.net_tape[2]], [data.net_tape[1], data.net_tape[2]]]
            : data.net_tape,
        };
        reset();
        // A chosen preset is complete: go straight to the check.
        setStep(setupId && data.court_corners ? 3 : 1);
        status.textContent = data.setup_rejected
          ? 'This preset was drawn with different lens settings. Match them or align the court again.'
          : data.court_corners ? '' : 'No saved court found. Align the starting outline before analyzing.';
      } else {
        draw();
        status.textContent = '';
      }
      panel.hidden = false;
      refresh.disabled = true;
    } catch (error) {
      if (number === requestNumber) status.textContent = error.message;
    } finally {
      if (number === requestNumber) pending = false;
    }
  }

  function showSetups(items, selected) {
    setups = items;
    setup.replaceChildren(new Option('Default calibration', ''));
    for (const item of items) setup.add(new Option(item.name, item.id));
    setup.value = selected;
  }

  const netPoints = () => edit.net_tape;

  // Two handles on each line that can confirm the depth: either 3 m line or the
  // built side. Spread out, as a low camera sees them a few pixels apart.
  function referenceLines() {
    const places = missing === null ? [] : missing % 2
      ? [[2 * COURT_HALF_W, 0.2]]
      : [[COURT_HALF_L - COURT_ATTACK_LINE, 0.1], [COURT_HALF_L + COURT_ATTACK_LINE, 0.3], [2 * COURT_HALF_L, 0.2]];
    return places.map(([depth, share]) => ({
      depth,
      ends: reference?.depth === depth ? reference.ends
        : [share, 1 - share].map(t => court?.point(court.baseLength * t, depth)),
    })).filter(line => line.ends.every(Boolean));
  }

  function handles() {
    const current = editing();
    if (current === 'review') return [];
    if (current === 'net') return netPoints().map((at, index) => ({ at, index }));
    if (current === 'corners') return edit.court_corners.map((at, index) => ({ at, index }));
    return [
      ...anchors.flatMap((points, edge) => edge === missing ? []
        : points.map((at, end) => ({ at, edge, end }))),
      ...referenceLines().flatMap(({ depth, ends }) => ends.map((at, end) => ({ at, depth, end, ends }))),
    ];
  }
  const sameHandle = (a, b) => ['index', 'edge', 'end', 'depth'].every(key => a[key] === b[key]);

  // Draws the outline, guides, net tape and handles. `map` turns native frame
  // coordinates into the target canvas; the magnifier passes a zoomed map and
  // thin strokes so the lines never hide the edge being aligned.
  function drawScene(ctx, map, unit, hollowHandles = false) {
    function line(points, color, dashed = false) {
      ctx.beginPath();
      points.map(map).forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.setLineDash(dashed ? [6 * unit, 4 * unit] : []);
      ctx.strokeStyle = '#14202c';
      ctx.lineWidth = 4 * unit;
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * unit;
      ctx.stroke();
    }
    const valid = courtCornersAreConvex(edit.court_corners) && !unsolved;
    const outline = valid ? '#45ffc3' : '#ff6974';
    if (editing() === 'lines' && missing !== null) {
      const corner = i => edit.court_corners[(missing + i) % 4];
      line([1, 2, 3, 4].map(corner), outline);
      line([corner(0), corner(1)], outline, true);
      if (unsolved) anchors.forEach((points, edge) => { if (edge !== missing) line(points, outline); });
    } else {
      line([...edit.court_corners, edit.court_corners[0]], outline);
    }
    const guides = valid && courtGuideLines(edit.court_corners);
    if (guides) {
      for (const [name, segment] of Object.entries(guides)) {
        if (name !== 'center_line' || step === 1) line(segment, '#fff', true);
      }
      // Show the same three segments that the completed analysis will draw.
      // The net handles remain in native image pixels; neither post detection
      // nor a second display coordinate system supplies their X coordinates.
      const [a, b] = guides.center_line;
      if (step !== 1 && Math.abs(b[0] - a[0]) > 1e-6) {
        const floorY = x => a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]);
        const floor = netPoints().map(([x]) => [x, floorY(x)]);
        const top = netPoints().reduce((sum, [, y]) => sum + y, 0) / 2;
        const floorMid = (floor[0][1] + floor[1][1]) / 2;
        const height = netProfile.value === 'men' ? 2.43 : 2.34;
        const depth = (floorMid - top) / height;
        line(netPoints().map(([x, y]) => [x, y + depth]), '#ff8c00');
        line(floor, '#ff00ff');
      }
    }
    if (step !== 1) line(netPoints(), '#ffcb55');
    for (const handle of handles()) {
      const [x, y] = map(handle.at);
      const handleColor = editing() === 'net' ? '#ffcb55' : handle.depth ? '#fff' : '#45ffc3';
      ctx.beginPath();
      ctx.arc(x, y, 6 * unit, 0, 2 * Math.PI);
      ctx.setLineDash([]);
      if (hollowHandles) {
        ctx.lineWidth = 2 * unit;
        ctx.strokeStyle = handleColor;
        ctx.stroke();
        continue;
      }
      ctx.fillStyle = handleColor;
      ctx.fill();
      ctx.strokeStyle = '#14202c';
      ctx.stroke();
    }
    return valid;
  }

  function draw() {
    if (!edit) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const valid = drawScene(ctx, p => p, Math.max(1, canvas.width / 900));
    if (loupeAt) drawLoupe(loupeAt);
    const lines = 'Place two green handles on each line; drag between them to move the whole line. ';
    hint.textContent = unsolved ? 'These three lines cannot form a court. Move the green handles onto the court lines.'
      : !valid ? 'Court edges cross. Adjust the handles before analyzing.' : {
        lines: missing === null ? lines
          : lines + (confirmed ? 'The dashed side follows the line you placed across the court. '
            : 'The dashed side is an estimate built from the other three. ') +
            (missing % 2 ? 'Put its two white handles on the line to make it exact.'
              : 'Put the two white handles of one line, a 3 m line or that side, on its paint to make it exact.'),
        corners: 'Drag visible corners. Switch to Side lines for corners outside the frame.',
        net: 'Drag each gold handle to its end of the net tape. The floor divider follows the court centre line. Net height comes from Net profile below.',
        review: 'Check the court, 3 m lines and net against the picture. Save a preset to reuse this camera position, or start the analysis below.',
      }[editing()];
    savePreset.disabled = !valid;
  }

  // Magnifier: a native-resolution crop around the dragged handle (or a handle
  // under the pointer), so lines meet the real court paint, not a blurry
  // downscaled preview. It sits in the corner away from the pointer.
  const loupe = el('calibrationLoupe');
  const LOUPE_CSS_PX = 220;
  let fullFrame = null, loupeAt = null;
  // Native pixels shown across the magnifier; the mouse wheel changes it.
  let loupeSpan = null;

  function loadFullFrame(selectedPath, seconds) {
    const frame = new Image();
    frame.onload = () => { if (fullFrame === frame && loupeAt) drawLoupe(loupeAt); };
    frame.src = '/api/analysis_calibration/frame?' +
      new URLSearchParams({ video_path: selectedPath, seconds: String(seconds),
        lens_correction: JSON.stringify(lensSettings()) });
    fullFrame = frame;
  }

  function hideLoupe() {
    loupeAt = null;
    loupe.hidden = true;
  }

  function drawLoupe(p) {
    loupeAt = p;
    const dpr = window.devicePixelRatio || 1;
    const size = Math.round(LOUPE_CSS_PX * dpr);
    if (loupe.width !== size) loupe.width = loupe.height = size;
    loupeSpan ??= Math.max(60, Math.round(canvas.width / 16));
    const span = loupeSpan, x0 = p[0] - span / 2, y0 = p[1] - span / 2, k = size / span;
    const ctx = loupe.getContext('2d');
    ctx.fillStyle = '#0b1118';
    ctx.fillRect(0, 0, size, size);
    const sharp = fullFrame && fullFrame.complete && fullFrame.naturalWidth === canvas.width;
    const source = sharp ? fullFrame : image;
    const scale = source.naturalWidth / canvas.width;
    if (source.naturalWidth) {
      ctx.imageSmoothingEnabled = !sharp;
      ctx.drawImage(source, x0 * scale, y0 * scale, span * scale, span * scale, 0, 0, size, size);
    }
    drawScene(ctx, ([x, y]) => [(x - x0) * k, (y - y0) * k], 0.6 * dpr, true);
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(255,255,255,.85)';
    ctx.lineWidth = dpr;
    const c = size / 2, gap = 6 * dpr, arm = 16 * dpr;
    ctx.beginPath();
    ctx.moveTo(c - gap - arm, c); ctx.lineTo(c - gap, c);
    ctx.moveTo(c + gap, c); ctx.lineTo(c + gap + arm, c);
    ctx.moveTo(c, c - gap - arm); ctx.lineTo(c, c - gap);
    ctx.moveTo(c, c + gap); ctx.lineTo(c, c + gap + arm);
    ctx.stroke();
    ctx.font = `600 ${11 * dpr}px system-ui`;
    ctx.fillStyle = 'rgba(255,255,255,.9)';
    ctx.fillText(`${Math.round(p[0])}, ${Math.round(p[1])}${sharp ? '' : ' · loading full frame…'}`, 6 * dpr, size - 7 * dpr);
    const left = p[0] < canvas.width / 2;
    loupe.style.left = left ? '' : '8px';
    loupe.style.right = left ? '8px' : '';
    loupe.hidden = false;
  }

  function nearestHandle(p) {
    const limit = 14 * canvas.width / canvas.getBoundingClientRect().width;
    let best = null, bestDistance = limit;
    for (const handle of handles()) {
      const d = Math.hypot(p[0] - handle.at[0], p[1] - handle.at[1]);
      if (d < bestDistance) { best = handle; bestDistance = d; }
    }
    return best;
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * canvas.width / rect.width,
            (event.clientY - rect.top) * canvas.height / rect.height];
  }

  canvas.addEventListener('pointerdown', event => {
    if (!edit || pending || drag || event.button !== 0) return;
    const p = point(event);
    const distance = q => Math.hypot(p[0] - q[0], p[1] - q[1]);
    let closest = 14 * canvas.width / canvas.getBoundingClientRect().width;
    const handle = nearestHandle(p);
    if (handle) drag = { handle };
    if (!drag && editing() === 'lines') {
      const segments = [
        ...anchors.flatMap((ends, edge) => edge === missing ? [] : { ends, edge }), ...referenceLines()];
      segments.forEach(segment => {
        const [a, b] = segment.ends;
        const dx = b[0] - a[0], dy = b[1] - a[1];
        const t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
        const d = distance([a[0] + t * dx, a[1] + t * dy]);
        if (t >= 0 && t <= 1 && d < closest) {
          closest = d;
          drag = segment;
        }
      });
    }
    if (drag) {
      drag.last = p;
      drag.pointerId = event.pointerId;
      canvas.setPointerCapture(event.pointerId);
      drawLoupe(drag.handle ? drag.handle.at : p);
    }
  });

  canvas.addEventListener('pointermove', event => {
    if (!edit) return;
    if (!drag) {
      if (event.pointerType !== 'mouse') return;
      const handle = nearestHandle(point(event));
      if (handle) drawLoupe(handle.at); else hideLoupe();
      return;
    }
    if (drag.pointerId !== event.pointerId) return;
    const p = point(event);
    const handle = drag.handle;
    if (editing() === 'net') {
      const net = edit.net_tape;
      const x = handle.index === 0
        ? Math.max(0, Math.min(net[1][0] - 1, p[0]))
        : Math.max(net[0][0] + 1, Math.min(canvas.width - 1, p[0]));
      net[handle.index] = [x, Math.max(1, Math.min(canvas.height - 1, p[1]))];
    } else if (editing() === 'corners') {
      edit.court_corners[handle.index] = p;
      confirmed = true;
    } else if (handle?.depth || drag.depth) {
      const { depth, ends } = handle || drag;
      if (reference?.depth !== depth) reference = { depth, ends };
      const shift = p.map((v, i) => v - drag.last[i]);
      reference.ends = reference.ends.map((q, end) =>
        !handle ? q.map((v, i) => v + shift[i]) : end === handle.end ? p : q);
      confirmed = true;
      buildMissingSide();
    } else {
      if (drag.edge !== undefined) {
        anchors[drag.edge] = anchors[drag.edge].map(([x, y]) =>
          [x + p[0] - drag.last[0], y + p[1] - drag.last[1]]);
      } else {
        anchors[handle.edge][handle.end] = p;
      }
      buildMissingSide();
    }
    drag.last = p;
    loupeAt = (handle && handles().find(other => sameHandle(other, handle))?.at) || p;
    draw();
  });

  canvas.addEventListener('lostpointercapture', () => { drag = null; hideLoupe(); });
  canvas.addEventListener('pointerleave', () => { if (!drag) hideLoupe(); });
  canvas.addEventListener('wheel', event => {
    if (!loupeAt) return;
    event.preventDefault();
    const factor = event.deltaY > 0 ? 1.2 : 1 / 1.2;
    loupeSpan = Math.max(24, Math.min(canvas.width / 4, loupeSpan * factor));
    drawLoupe(loupeAt);
  }, { passive: false });
  input.addEventListener('input', close);
  input.addEventListener('change', () => {
    if (input.value.trim()) load();
  });
  function updateLensLabels() {
    el('lensCorrectionSettings').hidden = !lensEnabled.checked;
    el('lensFovValue').textContent = lensFov.value + '°';
    el('lensBalanceValue').textContent = Math.round(Number(lensBalance.value) * 100) + '%';
    const manual = !lensPreset?.value || lensPreset.value === 'manual';
    el('lensManualSettings').hidden = !manual;
    el('lensHyperSmoothSettings').hidden = manual;
  }
  function changeLens() {
    // Raw-image handles cannot survive a change to the image projection.
    const seconds = Number(time.value);
    close();
    setPreviewTime(seconds);
    updateLensLabels();
    if (input.value.trim()) load();
  }
  lensEnabled?.addEventListener('change', changeLens);
  [lensPreset, lensHyperSmooth].forEach(control => control?.addEventListener('change', changeLens));
  [lensFov, lensBalance].forEach(control => {
    control?.addEventListener('input', updateLensLabels);
    control?.addEventListener('change', changeLens);
  });
  el('previewCalibration').addEventListener('click', () => load({ keepEdits: Boolean(edit) }));
  el('seekCalibration').addEventListener('click', () => seek(Number(time.value)));
  time.addEventListener('keydown', event => {
    if (event.key === 'Enter') seek(Number(time.value));
  });
  timeline.addEventListener('input', () => { time.value = timeline.value; });
  timeline.addEventListener('change', () => seek(Number(timeline.value)));
  el('previewBack').addEventListener('click', () => seek(Number(time.value) - 5));
  el('previewForward').addEventListener('click', () => seek(Number(time.value) + 5));
  setup.addEventListener('change', () => {
    // Corrected-image geometry needs the same correction it was drawn with.
    const lens = setups.find(item => item.id === setup.value)?.lens_correction;
    if (lens && lensEnabled) {
      lensEnabled.checked = true;
      lensPreset.value = lens.preset || 'manual';
      lensBalance.value = lens.balance;
      if (lens.hypersmooth) lensHyperSmooth.value = lens.hypersmooth;
      if (lens.horizontal_fov_deg) lensFov.value = lens.horizontal_fov_deg;
      updateLensLabels();
    }
    load({ setupId: setup.value });
  });

  async function storePreset() {
    const name = presetName.value.trim();
    if (!edit || pending || savePreset.disabled) return;
    if (!name) {
      presetStatus.textContent = 'Enter a preset name first.';
      return;
    }
    const existing = setups.find(item => item.name.toLowerCase() === name.toLowerCase());
    if (existing && !window.confirm(`Replace preset “${existing.name}”?`)) return;
    const number = requestNumber;
    const [left, right] = edit.net_tape;
    savePreset.disabled = true;
    presetStatus.textContent = 'Saving…';
    try {
      const response = await fetch('/api/court_setups', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name, court_corners: edit.court_corners,
          frame_width: edit.frame_width, frame_height: edit.frame_height,
          net_line_points: edit.net_tape,
          net_y: (left[1] + right[1]) / 2, net_x_left: left[0], net_x_right: right[0],
          lens_correction: edit.lens_correction, lens_profile_sha256: edit.lens_profile_sha256,
        }),
      });
      const saved = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(saved.error || `Saving failed (HTTP ${response.status}).`);
      // The video may have changed meanwhile; its editor lists presets itself.
      if (number !== requestNumber) return;
      // Only the list changes: reloading would discard the current edits.
      showSetups([saved, ...setups.filter(item => item.id !== saved.id)], saved.id);
      presetStatus.textContent = `Saved “${saved.name}”. Choose it under Preset for other videos from this camera position.`;
    } catch (error) {
      if (number === requestNumber) presetStatus.textContent = error.message;
    } finally {
      savePreset.disabled = false;
    }
  }
  savePreset.addEventListener('click', storePreset);
  presetName.addEventListener('keydown', event => { if (event.key === 'Enter') storePreset(); });
  stepButtons.forEach((button, i) => button.addEventListener('click', () => setStep(i + 1)));
  back.addEventListener('click', () => setStep(Math.max(1, step - 1)));
  next.addEventListener('click', () => setStep(Math.min(3, step + 1)));
  el('resetCalibration').addEventListener('click', reset);
  el('cancelCalibration').addEventListener('click', () => {
    if (lensEnabled) { lensEnabled.checked = false; updateLensLabels(); }
    close();
  });
  mode.addEventListener('change', () => {
    drag = null;
    hideLoupe();
    if (mode.value === 'lines') startLines(); else unsolved = false;
    draw();
  });
  autoSide.addEventListener('change', () => {
    drag = null;
    startLines();
    draw();
  });
  netProfile.addEventListener('change', draw);

  return {
    analysisOptions(selectedPath) {
      if (pending) throw new Error('Wait for the calibration preview to load.');
      const lens = lensSettings();
      const editedLens = edit?.lens_correction;
      if (lens && (!edit || selectedPath !== path ||
          !editedLens || !sameLens(editedLens, lens))) {
        throw new Error('Preview the lens correction and align the court before analyzing.');
      }
      if (!edit || selectedPath !== path) return {};
      if (unsolved || !courtCornersAreConvex(edit.court_corners)) throw new Error('Fix the court outline before analyzing.');
      return { calibration: structuredClone(edit), ...(lens ? { lens_correction: lens } : {}) };
    },
  };
})();
