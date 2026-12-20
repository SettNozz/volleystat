// Drive the shipped calibration editor: three sides build the fourth, steps
// choose what can be dragged, and a preset round-trips. No browser needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const W = 3840, H = 2160;
const context = new Proxy({}, { get(target, key) { return target[key] ?? (() => {}); } });

// Ground truth: a pinhole camera looking along the court. Camera x is right,
// y down, z forward; `roll` tilts the horizon, `shift` moves the optical centre
// as a crop or stabilisation does.
function camera({ focal, height, distance, pitch, yaw = 0, roll = 0, side = 0, shift = [0, 0] }) {
  const rad = degrees => degrees * Math.PI / 180;
  return (x, y) => {
    // World y=-9 is the far baseline, +9 the near one.
    let [cx, cy, cz] = [x - side, height, 9 + distance - y];
    [cx, cz] = [cx * Math.cos(rad(yaw)) - cz * Math.sin(rad(yaw)), cx * Math.sin(rad(yaw)) + cz * Math.cos(rad(yaw))];
    [cy, cz] = [cy * Math.cos(rad(pitch)) - cz * Math.sin(rad(pitch)), cy * Math.sin(rad(pitch)) + cz * Math.cos(rad(pitch))];
    [cx, cy] = [cx * Math.cos(rad(roll)) - cy * Math.sin(rad(roll)), cx * Math.sin(rad(roll)) + cy * Math.cos(rad(roll))];
    return [W / 2 + shift[0] + focal * cx / cz, H / 2 + shift[1] + focal * cy / cz];
  };
}
const CORNERS = [[-4.5, -9], [4.5, -9], [4.5, 9], [-4.5, 9]];
const scenes = {
  'end on': camera({ focal: 2000, height: 3, distance: 6, pitch: 8 }),
  'turned and rolled': camera({ focal: 1250, height: 4, distance: 5, pitch: 20, yaw: 12, roll: 3, side: 2 }),
};
const close = (actual, expected, tolerance, message) => actual.forEach((p, i) => {
  const error = Math.hypot(p[0] - expected[i][0], p[1] - expected[i][1]);
  assert.ok(error < tolerance, `${message}: corner ${i} is ${error.toFixed(2)} px off`);
});

function editor(data, { confirm = () => true } = {}) {
  const elements = new Map(), posts = [];
  const el = id => {
    if (!elements.has(id)) elements.set(id, {
      value: '', checked: false, hidden: false, style: {}, listeners: {}, naturalWidth: 1600,
      addEventListener(event, handler) { this.listeners[event] = handler; },
      getContext() { return context; },
      getBoundingClientRect() { return { left: 0, top: 0, width: W / 4, height: H / 4 }; },
      setPointerCapture() {}, replaceChildren() {}, add() {},
    });
    return elements.get(id);
  };
  Object.entries({ videoPath: 'a.mp4', previewTime: '0', calibrationMode: 'lines',
    calibrationAutoSide: 'far', netProfile: 'mixed' }).forEach(([id, value]) => { el(id).value = value; });
  const requests = [];
  const sandbox = {
    document: { getElementById: el }, window: { devicePixelRatio: 1, confirm },
    structuredClone, URLSearchParams, Option: class {},
    Image: class { constructor() { this.naturalWidth = W; this.complete = true; } },
    fetch: async (url, options) => {
      const body = JSON.parse(options.body);
      if (url === '/api/court_setups') {
        posts.push(body);
        return { ok: true, json: async () => ({ id: 'new', ...body }) };
      }
      requests.push(body);
      return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({
        image: 'x', frame_width: W, frame_height: H, last_second: 10, setups: [],
        net_tape: [[800, 700], [3000, 700]], ...data, lens_correction: body.lens_correction }) };
    },
  };
  vm.createContext(sandbox);
  for (const name of ['court_geometry.js', 'upload_calibration.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../../viewer/static', name), 'utf8'), sandbox);
  }
  const run = code => JSON.parse(JSON.stringify(vm.runInContext(code, sandbox) ?? null));
  const event = ([x, y]) => ({ clientX: x / 4, clientY: y / 4, pointerId: 1, button: 0, pointerType: 'mouse' });
  return {
    el, posts, requests, run,
    click: id => el(id).listeners.click(),
    settle: () => new Promise(resolve => setImmediate(resolve)),
    calibration: () => run("uploadCalibration.analysisOptions('a.mp4').calibration"),
    drag(from, to) {
      const canvas = el('calibrationCanvas');
      canvas.listeners.pointerdown(event(from));
      canvas.listeners.pointermove(event(to));
      canvas.listeners.lostpointercapture();
    },
  };
}

(async () => {
  // Geometry: every side can be rebuilt from the other three.
  for (const [name, project] of Object.entries(scenes)) {
    const truth = CORNERS.map(([x, y]) => project(x, y));
    const { run } = editor({});
    for (const missing of [0, 1, 2, 3]) {
      const focal = run(`fitCourtFocal(courtEdgeAnchors(${JSON.stringify(truth)}, ${W}, ${H}), ${missing}, ${W}, ${H},
        [{x: ${missing % 2 ? 18 : 9}, depth: ${missing % 2 ? 9 : 18}, at: ${JSON.stringify(truth[missing])}}])`);
      const court = run(`solveCourtFromThreeSides(courtEdgeAnchors(${JSON.stringify(truth)}, ${W}, ${H}), ${missing}, ${focal}, ${W}, ${H})`);
      close(court.corners, truth, 0.5, `${name}, side ${missing}`);
    }
    // World y = -9 stays the far side: image rows grow towards the camera.
    const guides = run(`courtGuideLines(${JSON.stringify(truth)})`);
    assert.ok(truth[0][1] < guides.center_line[0][1] && guides.center_line[0][1] < truth[3][1]);
  }
  const bowtie = editor({}).run(`solveCourtFromThreeSides(
    [[[0, 0], [1, 0]], [[900, 100], [100, 900]], [[200, 500], [800, 500]], [[100, 100], [900, 900]]], 0, 2000, ${W}, ${H})`);
  assert.equal(bowtie, null);

  // A new video: move six handles onto the lines, then two onto the 3 m line.
  const shifted = camera({ focal: 2000, height: 3, distance: 6, pitch: 8, yaw: 5, shift: [200, -150] });
  for (const [name, project] of Object.entries({ ...scenes, 'shifted centre': shifted })) {
    const truth = CORNERS.map(([x, y]) => project(x, y));
    const ui = editor({ court_corners: null });
    ui.click('previewCalibration');
    await ui.settle();
    assert.equal(ui.el('calibrationCourtTools').hidden, false);
    assert.match(ui.el('calibrationHint').textContent, /estimate/);
    const start = [[W * .2, H * .4], [W * .8, H * .4], [W * .97, H * .94], [W * .03, H * .94]];
    // The far corners move as soon as the side is built, so read real handles.
    let corners = ui.calibration().court_corners;
    assert.notDeepEqual(corners[0], start[0]);
    const anchors = ui.run(`courtEdgeAnchors(${JSON.stringify(start)}, ${W}, ${H})`);
    const goal = ui.run(`courtEdgeAnchors(${JSON.stringify(truth)}, ${W}, ${H})`);
    for (const edge of [2, 1, 3]) for (const end of [0, 1]) ui.drag(anchors[edge][end], goal[edge][end]);
    corners = ui.calibration().court_corners;
    close([corners[2], corners[3]], [truth[2], truth[3]], 0.5, `${name}, near corners`);
    // The far 3 m line (world y = -3) is 12 m from the near baseline.
    const H_ = ui.run(`courtHomography(${JSON.stringify(corners)})`);
    const at = (m, x, y) => {
      const w = m[2][0] * x + m[2][1] * y + m[2][2];
      return [(m[0][0] * x + m[0][1] * y + m[0][2]) / w, (m[1][0] * x + m[1][1] * y + m[1][2]) / w];
    };
    ui.drag(at(H_, 1.8, -3), project(1.8, -3));
    ui.drag(at(H_, -1.8, -3), project(-1.8, -3));
    close(ui.calibration().court_corners, truth, 1, `${name}, finished`);
    assert.doesNotMatch(ui.el('calibrationHint').textContent, /estimate/);
    // Moving another line keeps the depth that the user confirmed.
    ui.drag(goal[2][0], goal[2][0].map(v => v + 40));
    ui.drag(goal[2][0].map(v => v + 40), goal[2][0]);
    close(ui.calibration().court_corners, truth, 1, `${name}, after moving a line back`);
    // Switching the built side, or building none, keeps the finished outline.
    const finished = ui.calibration().court_corners;
    for (const side of ['near', 'left', 'right', 'none', 'far']) {
      ui.el('calibrationAutoSide').value = side;
      ui.el('calibrationAutoSide').listeners.change();
      assert.deepEqual(ui.calibration().court_corners, finished, side);
    }
    // Dragging between two reference handles moves that whole line.
    ui.drag(project(0, -9), project(0, -9).map((v, i) => v + 10 * i));
    const moved = ui.calibration().court_corners;
    assert.ok(Math.abs((moved[0][1] + moved[1][1] - truth[0][1] - truth[1][1]) / 2 - 10) < 4);
    close([moved[2], moved[3]], [truth[2], truth[3]], 1, `${name}, near side stays`);
  }

  // The shared default may come from another camera: shown as is, but the side
  // built after an edit is still called an estimate. A chosen preset is exact,
  // so nudging one line must not make the far side jump.
  const odd = CORNERS.map(([x, y]) => shifted(x, y));
  for (const setupId of ['', 'gym']) {
    const ui = editor({ court_corners: odd, setups: [{ id: 'gym', name: 'Gym' }] });
    ui.click('previewCalibration');
    await ui.settle();
    if (setupId) {
      ui.el('calibrationSetup').value = setupId;
      ui.el('calibrationSetup').listeners.change();
      await ui.settle();
      ui.click('calibrationStep1');
    }
    assert.deepEqual(ui.calibration().court_corners, odd);
    assert.equal(/estimate/.test(ui.el('calibrationHint').textContent), !setupId);
    if (setupId) {
      const handle = ui.run(`courtEdgeAnchors(${JSON.stringify(odd)}, ${W}, ${H})`)[2][0];
      ui.drag(handle, [handle[0], handle[1] + 1]);
      close(ui.calibration().court_corners, odd, 5, 'preset after a 1 px nudge');
    }
  }

  // Opening a saved court changes nothing, whatever step is shown.
  const saved = CORNERS.map(([x, y]) => scenes['end on'](x, y));
  const lens = { enabled: true, preset: 'gopro_hero10_wide', hypersmooth: 'on', balance: 0.5 };
  const questions = [];
  const ui = editor({ court_corners: saved, setups: [{ id: 'gym', name: 'Gym', lens_correction: lens }] },
    { confirm: text => { questions.push(text); return false; } });
  ui.click('previewCalibration');
  await ui.settle();
  assert.deepEqual(ui.calibration().court_corners, saved);
  ui.click('calibrationNext');
  assert.equal(ui.el('calibrationCourtTools').hidden, true);
  ui.drag(saved[3], [900, 900]);  // Court handles are locked in the net step.
  assert.deepEqual(ui.calibration().court_corners, saved);
  ui.drag([800, 700], [820, 690]);
  assert.deepEqual(ui.calibration().net_tape, [[820, 690], [3000, 700]]);
  ui.click('calibrationNext');
  assert.equal(ui.el('calibrationSaveTools').hidden, false);
  ui.drag([820, 690], [900, 600]);  // Nothing moves in the review step.
  assert.deepEqual(ui.calibration().net_tape, [[820, 690], [3000, 700]]);

  // Presets: a name is required, replacing asks first, edits survive saving.
  ui.click('saveCalibrationPreset');
  assert.match(ui.el('calibrationPresetStatus').textContent, /name first/);
  ui.el('calibrationPresetName').value = 'gym';
  ui.click('saveCalibrationPreset');
  assert.equal(questions.length, 1);
  assert.equal(ui.posts.length, 0);
  ui.el('calibrationPresetName').value = 'Hall B';
  ui.click('saveCalibrationPreset');
  await ui.settle();
  assert.deepEqual(ui.posts[0].net_line_points, [[820, 690], [3000, 700]]);
  assert.deepEqual(ui.posts[0].court_corners, saved);
  assert.equal(ui.el('calibrationSetup').value, 'new');
  assert.deepEqual(ui.calibration().net_tape, [[820, 690], [3000, 700]]);

  // A preset brings its lens correction along and opens at the check.
  ui.el('calibrationSetup').value = 'gym';
  ui.run('0');
  ui.el('lensPreset').value = 'manual';
  ui.el('calibrationSetup').listeners.change();
  await ui.settle();
  assert.equal(ui.requests.at(-1).setup_id, 'gym');
  assert.deepEqual(ui.requests.at(-1).lens_correction, lens);
  assert.equal(ui.el('calibrationSaveTools').hidden, false);
  console.log('Calibration workflow passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
