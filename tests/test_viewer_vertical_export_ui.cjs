// Run with: node --test tests/test_viewer_vertical_export_ui.cjs
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {readFileSync} = require('node:fs');
const vm = require('node:vm');

function fixture(rallies, responses = []) {
  class Element {
    children = []; value = ''; disabled = false; hidden = true; textContent = ''; listeners = {};
    replaceChildren(...children) { this.children = children; }
    addEventListener(name, handler) { this.listeners[name] = handler; }
  }
  const nodes = new Map();
  const element = id => nodes.get(id) || nodes.set(id, new Element()).get(id);
  const vid = {currentTime: 0, paused: true, seeking: false, listeners: {},
    addEventListener(name, handler) { this.listeners[name] = handler; }};
  const requests = [], seeks = [];
  const hidden = {start_frame: 90, end_frame: 95};
  const context = vm.createContext({
    JOB_ID: 'job 1', FPS: 30, RALLIES: rallies, RAW_RALLIES: [hidden, ...rallies], vid, setTimeout,
    document: {getElementById: element, createElement: () => new Element(), activeElement: null},
    rallyStartFrame: rally => rally.start_frame,
    formatTime: seconds => `0:${String(Math.floor(seconds)).padStart(2, '0')}`,
    seekAndPlay: (frame, play) => seeks.push([frame, play]),
    fetch: async (url, options) => {
      requests.push([url, options?.body]);
      const {http = 200, ...body} = responses.shift();
      return {ok: http < 400, status: http, json: async () => body};
    },
  });
  vm.runInContext(readFileSync('viewer/static/viewer_vertical_export.js', 'utf8'), context);
  vm.runInContext('verticalExport.pollMs = 0; initVerticalExport();', context);
  return {context, element, vid, requests, seeks, run: source => vm.runInContext(source, context)};
}
const RALLIES = [{start_frame: 300, end_frame: 450}, {start_frame: 900, end_frame: 1200}];

test('rally select follows playback, and choosing a rally moves the video', () => {
  const {element, vid, seeks} = fixture(RALLIES);
  const select = element('verticalRally');
  assert.deepEqual(select.children.map(o => o.textContent), ['Rally 1 · 0:10 · 5 s', 'Rally 2 · 0:30 · 10 s']);
  assert.equal(select.value, '0');
  vid.currentTime = 31;
  vid.listeners.timeupdate();
  assert.equal(select.value, '1');
  select.value = '0';
  select.listeners.change();
  assert.deepEqual(seeks, [[300, false]]);
});

test('export polls to completion and offers the file', async () => {
  const {element, requests, vid, run} = fixture(RALLIES, [
    {id: 'abc', status: 'queued', progress: 0}, {id: 'abc', status: 'running', progress: 40},
    {id: 'abc', status: 'done', progress: 100}]);
  vid.currentTime = 31;
  vid.listeners.timeupdate();
  await run('exportVerticalRally()');
  // Index 2 in the server list: a hidden rally precedes both visible ones.
  assert.deepEqual(requests[0], ['/api/vertical_export/job%201', '{"rally":2}']);
  assert.equal(requests.length, 3);
  assert.equal(element('verticalStatus').textContent, 'Rally 2: ready.');
  assert.equal(element('verticalDownload').href, '/api/vertical_export/job%201/abc/file');
  assert.equal(element('verticalDownload').hidden, false);
  assert.equal(element('verticalExport').disabled, false);
});

test('errors are shown, hide the old download and allow a retry', async () => {
  for (const response of [{http: 409, error: 'The original video is not available'},
    {id: 'a', status: 'error', message: 'The original video is not available'}]) {
    const {element, run} = fixture(RALLIES, [response]);
    element('verticalDownload').hidden = false;
    await run('exportVerticalRally()');
    assert.equal(element('verticalStatus').textContent, 'Rally 1: The original video is not available');
    assert.equal(element('verticalDownload').hidden, true);
    assert.equal(element('verticalExport').disabled, false);
  }
});

test('a result without rallies disables the export', () => {
  const {element} = fixture([]);
  assert.equal(element('verticalExport').disabled, true);
  assert.equal(element('verticalStatus').textContent, 'No rallies in this result.');
});
