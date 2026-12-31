const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ts = require('typescript');
function load(path) {
  const target = { exports: {} };
  vm.runInNewContext(ts.transpileModule(fs.readFileSync(path, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText, { module: target, exports: target.exports });
  return target.exports;
}
const { searchPeople } = load('lib/person-search.ts');
const { overlayFrame, visibleDetections, visibleFaceBoxes } = load('lib/person-overlay.ts');
const track = (id, upper, lower) => ({ track_key: `CAM-1:${id}`, camera_id: 'CAM-1', local_track_id: id,
  clothing_colors: { upper: { name: upper }, lower: { name: lower } } });
const tracks = [track(1, 'white', 'black'), track(2, 'black', 'white'), track(3, 'blue', 'black'), track(4, 'unknown', 'black')];
test('BM25 binds colors to body parts, normalizes Vietnamese and excludes conflicting colors', () => {
  for (const query of ['áo trắng quần đen', 'AO TRANG QUAN DEN', 'tìm người áo trắng quần đen', 'shirt white pants black']) {
    const results = searchPeople(tracks, query);
    assert.equal(results.length, 1); assert.equal(results[0].track.local_track_id, 1);
    assert.ok(results[0].score > 0);
  }
  assert.equal(searchPeople(tracks, 'áo xanh dương quần đen')[0].track.local_track_id, 3);
  assert.equal(searchPeople(tracks, 'áo đỏ').length, 0);
  assert.equal(searchPeople(tracks, 'áo trắng balô').length, 0);
  assert.equal(searchPeople(tracks, 'không áo trắng').length, 0);
  assert.equal(searchPeople(tracks, '').length, 4);
  assert.equal(searchPeople(tracks, 'quần đen').length, 3);
});
test('focus draws only selected local ID, other cameras hide all and stale frames vanish', () => {
  const a = { local_track_id: 1 }, b = { local_track_id: 2 };
  const camera = { fps: 6, frames: [{ time_seconds: 0, detections: [a, b] }, { time_seconds: .33, detections: [b] }] };
  assert.equal(visibleDetections(camera, .1, 1).length, 1);
  assert.equal(visibleDetections(camera, .1, 1)[0], a);
  assert.equal(visibleDetections(camera, .4, 1).length, 0);
  assert.equal(visibleDetections(camera, .1, null).length, 2);
  assert.equal(visibleDetections(camera, .1, null, true).length, 0);
  assert.equal(visibleDetections(camera, 2, null).length, 0);
  assert.equal(visibleDetections(camera, -.1, null).length, 0);
});

test('face boxes follow the active frame and disappear after a detection gap', () => {
  const faceBoxes = [[10, 12, 24, 30]];
  const camera = { fps: 5, frames: [
    { time_seconds: .2, detections: [], face_boxes: faceBoxes },
    { time_seconds: .4, detections: [] },
  ] };
  assert.equal(overlayFrame(camera, .1), undefined);
  assert.equal(overlayFrame(camera, .3).face_boxes, faceBoxes);
  assert.equal(overlayFrame(camera, .4).face_boxes, undefined);
  assert.equal(overlayFrame(camera, .8), undefined);
});

test('face overlay rejects full-body boxes and ambiguous face ownership', () => {
  const person = { xyxy: [10, 20, 70, 220] };
  const face = [25, 25, 52, 55];
  const frame = { detections: [person], face_boxes: [person.xyxy, face] };
  assert.deepEqual(Array.from(visibleFaceBoxes(frame)), [face]);
  assert.equal(visibleFaceBoxes({ ...frame, detections: [person, person] }).length, 0);
});

test('school replay uses the 5 Hz analysis cadence over the 25 fps video', () => {
  const { replayFrame } = load('lib/track-trail.ts');
  const camera = { fps: 25, frames: [{ time_seconds: 0 }, { time_seconds: .2 }, { time_seconds: .4 }] };
  assert.equal(replayFrame(camera, .15), camera.frames[0]);
  assert.equal(replayFrame(camera, .39), camera.frames[1]);
  assert.equal(replayFrame(camera, .8), undefined);
});
