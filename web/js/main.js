// Page controller: camera and photo input, face landmarks (MediaPipe, main thread),
// live scoring and the "explain this frame" analysis (ONNX Runtime, in a worker).

import { readScore, probability, shareBelow, scorePerMargin, stackedScore, cropMatrix, stageMatrix } from './geometry.js';
import { REGIONS, VIEWS, FACE_LABELS, CONTEXT_LABELS, labelRegions } from './regions.js';
import { createEngine, WHAT_IFS, GLANCE, GLANCE_METRES, fetchPacked } from './engine.js';
import { MEASURES, geometry, pose as headPose, regionTones, tones } from './measures.js';
import { WARPABLE } from './warp.js';
import { TONABLE } from './tone.js';
import { createRankRows, createWarpRows, createGlanceChart, createSweepChart, sweepBins, sweepBinOf, SWEEP_BINS, SWEEP_KEEP } from './extras.js';
import { el, tip, hi, rich, signed, pct, onThemeChange, asRead, createStrip, createTimeline, createRows, createViewRows, createFaceMap, createCamPanel, cropBox } from './charts.js';
import { T, N, say, phrase, onLanguage, LANGUAGES, language, setLanguage, missingKeys, staticKeys } from './i18n.js';

const $ = (id) => document.getElementById(id);
const ROOT = new URL('../', import.meta.url).href;
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const LOAD_ORDER = ['insightface', 'mobileclip', 'fairface']; // smallest first, so a reading appears early
const OCCLUSION_GRID = { insightface: 6, mobileclip: 8, fairface: 7 };

// ---- engine client: worker when possible, same code inline otherwise -------------------
async function connectEngine() {
  try {
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const pending = new Map();
    let seq = 0, dead = null;
    worker.onmessage = ({ data }) => {
      const p = pending.get(data.id);
      if (!p) return;
      if (data.event) { if (p.onEvent) p.onEvent(data.event); return; }
      pending.delete(data.id);
      if (data.error) p.reject(Object.assign(new Error(data.error), { cancelled: data.cancelled }));
      else p.resolve(data.result);
    };
    worker.onerror = (e) => { dead = new Error(e.message || 'worker failed'); for (const p of pending.values()) p.reject(dead); pending.clear(); };
    const call = (method, args = {}, onEvent, transfer = []) =>
      new Promise((resolve, reject) => {
        if (dead) return reject(dead);
        const id = ++seq;
        pending.set(id, { resolve, reject, onEvent });
        worker.postMessage({ id, method, args }, transfer);
      });
    await Promise.race([call('ping'), new Promise((_, r) => setTimeout(() => r(new Error('worker timeout')), 10000))]);
    return { call, mode: 'worker' };
  } catch (err) {
    console.warn('Worker unavailable, running on the main thread:', err.message);
    const engine = createEngine({ baseUrl: ROOT });
    return { call: (method, args = {}, onEvent) => engine[method](args, onEvent || (() => {})), mode: 'inline' };
  }
}

// ---- state -----------------------------------------------------------------------------
let cfg, engine, landmarker;
let engineInfo = null; // { threads, runners, cores, copies, width, lanes }: models whose lanes differ work at the same time
const byId = {};
const ui = { models: {}, cams: {} };
const live = {}; // id -> { margin (smoothed), hist: [[t, score]] }
const combinedHist = [];
const stacked = { score: null, hist: [] }; // the stacked read, live
const loaded = new Set();
let source = null; // 'camera' | 'photo'
let stream = null, photoBitmap = null;
// The photo as chosen, kept so that it can be cropped again, and the part of it in use:
// { x, y, w, h } in its pixels, or null for all of it. photoBitmap is that part, as the models read it.
let photoOriginal = null, photoCrop = null;
let landmarks = null, landmarksAt = 0, lastDetect = 0;
let points3 = null; // the same landmarks with depth (x, y, z in pixels), for measurements and head pose
let scoring = false, heavy = 0, wantExplain = false;
let trackerReady = null; // resolves when the face tracker has loaded
let photoSeq = 0;
let photoReady = 0; // the photoSeq of the photo on show once its face has been found
let photoExplain = 0; // the photoSeq of a photo that is to be explained without a press of the button
let photoReading = false; // a photo is on show and its first read is not in yet: neither a read nor "no face" can be said
let liveSeq = 0; // goes up whenever the face or the source changes: a score asked for before that is dropped
const failed = new Set(); // models that could not be loaded
// Every model has either loaded or failed: only then is a "combined" number the three-model one.
const settled = () => loaded.size > 0 && loaded.size + failed.size >= cfg.models.length;
// The word beside a score. `even` is where a benchmark face is as likely to carry either label,
// which is not exactly 0 (see calibrate.py); the band is the same width on both sides of it.
const BAND = 15;
const sideOf = (s, even = 0) => (s > even + BAND ? 'female' : s < even - BAND ? 'male' : '');
const wordOf = (side) => (side === 'female' ? T('Female') : side === 'male' ? T('Male') : T('On the line'));
const evenOf = (m) => (m.calibration ? readScore(m, -m.calibration.b / m.calibration.a) : 0);
let liveAt = 0, liveRest = 0; // when the last live score ended, and how long the live read then rests (see tick)
let liveReads = 0;
let frame = null; // { bitmap, landmarks, from, at } of the explained frame, kept for re-runs and shown on its own
let analysis = null;
let view = 'combined';
let partMode = 'off'; // the part classifier on "Each part on its own": off, added to the tab's read, or alone

// Text that is written once is given as a function, so that it follows the language (i18n.js).
let statusNow = null; // what the status line says, so that the crop editor can put it back
const setStatus = (text) => { statusNow = text; say($('status'), text); };

// Explanations are folded away under "About this"; one switch opens or closes them all.
$('btnMore').addEventListener('click', () => {
  const b = $('btnMore'), open = b.getAttribute('aria-pressed') !== 'true';
  for (const d of document.querySelectorAll('details.more')) d.open = open;
  document.body.classList.toggle('explain', open); // rows also say what they measure
  b.setAttribute('aria-pressed', String(open));
  say(b, () => (open ? T('Hide explanations') : T('Show explanations')));
});
const TRACKING_FAILED = () => T('Face tracking could not run in this browser. It needs WebGL, which looks to be turned off here.');

// ---- static UI -------------------------------------------------------------------------
function buildModelRow(m) {
  const li = el('li', { class: 'model' }, $('models'));
  const head = el('div', { class: 'model-head' }, li);
  const name = el('span', { class: 'model-name', text: () => T(m.name) }, head);
  el('span', { class: 'model-kind', text: () => T(m.about.kind) }, name);
  const read = el('span', { class: 'model-read' }, head);
  el('i', { class: 'pill' }, read);
  const readText = el('span', { text: '' }, read);
  const stripHost = el('div', { class: 'strip' }, li);
  const strip = createStrip(stripHost, { female: m.reference.female.map((q) => readScore(m, q)), male: m.reference.male.map((q) => readScore(m, q)) }, { labels: false });
  const loadbar = el('div', { class: 'loadbar' }, li);
  const fill = el('i', {}, loadbar);
  const detail = el('p', { class: 'model-detail', text: () => T`Waiting to load (${(m.bytes / 1e6).toFixed(0)} MB)` }, li);
  ui.models[m.id] = { li, readText, strip, loadbar, fill, detail };
}

function buildCards() {
  const b = cfg.benchmark;
  say($('benchLede'), () =>
    T`Benchmarked on ${b.women.toLocaleString()} women and ${b.men.toLocaleString()} men, all adults, from FairFace's validation photos, run through this page's own face alignment. Averaged, the three put ${(cfg.ensemble.accuracy * 100).toFixed(1)}% of them on the side of the annotators' label.`);
  for (const m of cfg.models) {
    const card = el('article', { class: 'card' }, $('cards'));
    el('h3', { text: () => T(m.name) }, card);
    el('p', { class: 'kind', text: () => T(m.about.kind) + ' · ' + T(m.about.sees) }, card);
    const dl = el('dl', {}, card);
    const stat = (k, v) => { el('dt', { text: () => T(k) }, dl); el('dd', { text: v }, dl); };
    stat(N('Read as labelled'), (m.stats.accuracy * 100).toFixed(1) + '%');
    stat(N('Women read male'), (m.stats.womenCalledMale * 100).toFixed(1) + '%');
    stat(N('Men read female'), (m.stats.menCalledFemale * 100).toFixed(1) + '%');
    const about = el('details', { class: 'more' }, card);
    el('summary', { text: () => T('About this model') }, about);
    el('p', { text: () => T(m.about.trainedOn) }, about);
    el('p', { text: () => T(m.about.note) }, about);
    el('p', { text: () => T`The three figures count which side of this model's even point (read ${signed(evenOf(m))}) a benchmark face falls on.` }, about);
    const more = el('details', {}, card);
    el('summary', { text: () => T('Accuracy by FairFace group') }, more);
    const dl2 = el('dl', {}, more);
    for (const [g, v] of Object.entries(m.stats.byGroup)) { el('dt', { text: () => T(g) }, dl2); el('dd', { text: (v * 100).toFixed(1) + '%' }, dl2); }
    el('p', { class: 'src', text: () => `${T(m.about.source)} · ${T(m.about.license)} · ${(m.bytes / 1e6).toFixed(1)} MB` }, card);
  }
}

let viewRows, regionRows, whatifRows, faceMap, ensembleStrip, secondStrip = null, stackedStrip, timeline, idleMap;

function buildAnalysisUI() {
  const tabs = $('viewTabs');
  for (const id of VIEW_TABS()) {
    const b = el('button', { type: 'button', 'aria-pressed': String(id === view), text: () => tabLabel(id) }, tabs);
    b.addEventListener('click', () => {
      view = id;
      for (const x of tabs.children) x.setAttribute('aria-pressed', String(x === b));
      showViewChoice();
      renderAnalysis();
    });
  }
  if (cfg.views) {
    viewRows = createViewRows($('viewRows'), VIEWS.map((v) => ({ key: v.id, name: v.name, detail: v.detail, group: v.group })), { describe: describeView });
    for (const v of VIEWS) viewRows.update(v.id, shownViewRead(v.id));
    if (cfg.parts) describeParts();
    // noise, from the benchmark: between simulated captures of one face, and between a photo and its mirror image
    const worstOf = (key) => Math.round(Math.max(...Object.values(cfg.views.views).map((v) => (v[key] ? Math.max(v[key].amongWomen90, v[key].amongMen90) : 0))));
    const worst = worstOf('retest'), flipped = worstOf('mirror');
    say($('partsNote'), () =>
      T`Curves from ${cfg.views.women} benchmark women and ${cfg.views.men} men, each put through the same edit. ` +
      T('"Among women" and "among men" give the share of that group a part ranks above. AUC is how well a view tells the two groups apart: 0.5 is not at all, 1 is perfectly. ') +
      (worst ? T`The shares are not exact. A simulated second capture of the same benchmark face (slightly different tilt, framing, size, exposure, colour and focus) moved them by more than ${worst} points one time in ten for the least steady part. ` +
        (flipped ? T`The mirror image of the same photo moved them by more than ${flipped} one time in ten: a face and its mirror image do not read alike, so the side the head is turned to, the side the light comes from and the hair parting all count. ` : '') +
        T('Hover a row for its figures. Read several frames, with the head turned slightly each way, before trusting a gap of less than about 20 points.') : ''));
  } else $('partsBlock').hidden = true;
  regionRows = createRows($('regionRows'), REGIONS.map((r) => ({ key: r.id, name: r.name })), {
    onHover: (key, on) => faceMap.highlight(on ? REGIONS.findIndex((r) => r.id === key) : -1),
    describe: (key) => describeRegion(REGIONS.findIndex((r) => r.id === key)),
  });
  whatifRows = createRows($('whatifRows'), WHAT_IFS.map((w) => ({ key: w.id, name: w.name, detail: w.detail, group: w.group })), {
    describe: (key) => describeWhatIf(key),
  });
  faceMap = createFaceMap($('faceMap'), {
    onHover: (index, x, y) => {
      faceMap.highlight(index);
      regionRows.highlight(index >= 0 ? REGIONS[index].id : null);
      const lines = index >= 0 && describeRegion(index);
      if (lines) tip.show(lines, x, y); else tip.hide();
    },
  });
  // idle state: the region partition on an anonymous median face shape
  idleMap = labelRegions(Float32Array.from(cfg.meanFace), cfg.stage.size);
  faceMap.setFrame(null, idleMap, true);
  for (const m of cfg.models) {
    const host = el('div', { class: 'cam' }, $('cams'));
    ui.cams[m.id] = createCamPanel(host, m, { onOcclusion: (id) => analysis && aheadWant('occ', analysis.baseline, id) });
  }
  idleCams();
  $('baseline').addEventListener('change', () => showBaseline($('baseline').value));
  $('btnCopy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(exportAnalysis(), null, 1));
      say($('btnCopy'), () => T('Copied'));
    } catch { say($('btnCopy'), () => T('Copy blocked by the browser')); }
    setTimeout(() => say($('btnCopy'), () => T('Copy as JSON')), 1800);
  });
}

function idleCams() {
  const pts = Float32Array.from(cfg.meanFace), identity = [1, 0, 0, 1, 0, 0];
  for (const m of cfg.models) {
    const p = ui.cams[m.id];
    if (p.isIdle() || !analysis) p.setIdle(idleMap, cropMatrix(m.crop, m.inputSize, pts, identity, cfg.stage));
  }
}

// ---- live reading ----------------------------------------------------------------------
function resetLive() {
  liveSeq++;
  for (const k of Object.keys(live)) delete live[k];
  combinedHist.length = 0;
  stacked.score = null;
  stacked.hist.length = 0;
  renderLive();
}

function acceptScores(margins, instant, embeddings) {
  photoReading = false;
  const now = performance.now();
  liveReads++;
  const s2 = cfg.stack ? stackedScore(cfg.stack, margins, embeddings && embeddings[cfg.stack.embedding]) : null;
  stacked.score = s2 == null ? null : instant || stacked.score == null ? s2 : stacked.score + 0.4 * (s2 - stacked.score);
  if (s2 == null) stacked.hist.length = 0; else stacked.hist.push([now, stacked.score]);
  while (stacked.hist.length && now - stacked.hist[0][0] > 5000) stacked.hist.shift();
  for (const [id, margin] of Object.entries(margins)) {
    const st = live[id] || (live[id] = { margin, hist: [] });
    st.margin = instant ? margin : st.margin + 0.4 * (margin - st.margin);
    st.hist.push([now, readScore(byId[id], margin)]);
    while (st.hist.length && now - st.hist[0][0] > 5000) st.hist.shift();
  }
  const ids = Object.keys(live);
  if (ids.length) {
    const s = ids.reduce((sum, id) => sum + readScore(byId[id], live[id].margin), 0) / ids.length;
    combinedHist.push([now, s]);
    while (combinedHist.length && now - combinedHist[0][0] > 5000) combinedHist.shift();
    if (source === 'camera' && settled()) timeline.push(now, s);
  }
  renderLive();
}

function renderLive() {
  const ids = cfg.models.map((m) => m.id).filter((id) => live[id]);
  const votes = { female: 0, male: 0, '': 0 };
  let sum = 0;
  for (const m of cfg.models) {
    const u = ui.models[m.id], st = live[m.id];
    if (!st) {
      u.li.removeAttribute('data-read');
      u.readText.textContent = '';
      u.strip.set(null);
      if (loaded.has(m.id)) u.detail.textContent = source ? T('No face in view') : T('Ready');
      continue;
    }
    const s = readScore(m, st.margin), p = probability(m, st.margin), side = sideOf(s, evenOf(m));
    votes[side]++;
    sum += s;
    if (side) u.li.dataset.read = side; else u.li.removeAttribute('data-read');
    u.readText.textContent = `${wordOf(side)} ${signed(s)}`;
    const scores = st.hist.map((h) => h[1]);
    u.strip.set(s, Math.min(...scores), Math.max(...scores));
    u.detail.textContent = (side ? T`${pct(side === 'female' ? p : 1 - p)} confident` : T('about even')) + T` · above ${pct(shareBelow(m.reference.female, st.margin))} of benchmark women and ${pct(shareBelow(m.reference.male, st.margin))} of men`;
  }
  const hero = $('hero'), word = $('heroWord');
  if (!ids.length) {
    hero.removeAttribute('data-read');
    word.classList.add('idle-word');
    const reading = source === 'photo' && photoReading;
    word.replaceChildren(el('span', { text: reading ? T('Measuring…') : source ? T('No face in view') : T('No face yet') }));
    $('heroSub').textContent = reading ? '\u00a0' : source === 'photo' ? T('No face found in this photo.') : source ? T('Move into frame and face the camera.') : T('Three models vote once a face is in view.');
    ensembleStrip.set(null);
    // While a camera or a photo is in use, the second line and the stacked read keep their place, emptied, once
    // they have been shown: the page below must not jump each time the tracker loses the face and finds it again.
    const sub2 = $('heroSub2'), box = $('stacked');
    if (source && !sub2.hidden) sub2.textContent = '\u00a0'; else { sub2.hidden = true; $('stripSecond').hidden = true; $('secondNote').hidden = true; }
    if (secondStrip) secondStrip.set(null);
    if (source && !box.hidden) {
      box.removeAttribute('data-read');
      $('stackedWord').textContent = '\u2014';
      $('stackedSub').textContent = '\u00a0'; // a space keeps the line as tall as it was
      stackedStrip.set(null);
    } else box.hidden = true;
    return;
  }
  const s = sum / ids.length;
  const read = sideOf(s, cfg.ensemble.even);
  if (read) hero.dataset.read = read; else hero.removeAttribute('data-read');
  word.classList.remove('idle-word');
  word.replaceChildren(el('span', { text: wordOf(read) }), el('span', { class: 'score', text: signed(s) }));
  const scores = combinedHist.map((h) => h[1]);
  ensembleStrip.set(s, Math.min(...scores), Math.max(...scores));
  const pending = cfg.models.length - loaded.size - failed.size;
  const ref = cfg.ensemble.reference;
  const count = [votes.female && T.in('votes')`${votes.female} female`, votes.male && T.in('votes')`${votes.male} male`, votes[''] && T.in('votes')`${votes['']} on the line`].filter(Boolean).join(T(', '));
  // the benchmark curves are for all three models together: no rank from fewer
  $('heroSub').textContent = T`Models: ${count}` +
    (ids.length === cfg.models.length ? T` · above ${pct(shareBelow(ref.female, s))} of benchmark women and ${pct(shareBelow(ref.male, s))} of men` : '') +
    (pending ? T` · ${pending} still loading` : '') + (failed.size ? T` · ${failed.size} could not be loaded` : '');
  const other = cfg.second;
  $('heroSub2').hidden = !(other && ids.length === cfg.models.length);
  $('stripSecond').hidden = $('heroSub2').hidden; // the second crowd's histogram goes with its line
  $('secondNote').hidden = $('heroSub2').hidden || !cfg.labelShares || !(other.makeup || other.facialHair); // and so does the caution about who is in it
  if (secondStrip) secondStrip.set($('heroSub2').hidden ? null : s, Math.min(...scores), Math.max(...scores));
  if (!$('heroSub2').hidden) $('heroSub2').textContent = T`Among ${T(other.about)} (${other.name}): above ${pct(shareBelow(other.reference.female, s))} of women and ${pct(shareBelow(other.reference.male, s))} of men`;
  // the stacked read needs all three outputs and the embedding
  const t = stacked.score, box = $('stacked');
  box.hidden = t == null;
  if (t == null) return;
  const side = sideOf(t, cfg.stack.even);
  if (side) box.dataset.read = side; else box.removeAttribute('data-read');
  $('stackedWord').textContent = `${wordOf(side)} ${signed(t)}`;
  $('stackedSub').textContent = T`above ${pct(shareBelow(cfg.stack.reference.female, t))} of benchmark women and ${pct(shareBelow(cfg.stack.reference.male, t))} of men`;
  const seen = stacked.hist.map((h) => h[1]);
  stackedStrip.set(t, Math.min(...seen), Math.max(...seen));
}

// ---- landmarks -------------------------------------------------------------------------
let trackerParts = null; // what a tracker is made from, kept for the second one
async function makeTracker(runningMode) {
  if (!trackerParts) {
    trackerParts = (async () => ({
      vision: await import(ROOT + 'vendor/mediapipe/vision_bundle.mjs'),
      files: { wasmLoaderPath: ROOT + 'vendor/mediapipe/wasm/vision_wasm_internal.js', wasmBinaryPath: ROOT + 'vendor/mediapipe/wasm/vision_wasm_internal.wasm' },
      model: await fetchPacked(ROOT + 'vendor/mediapipe/face_landmarker.task'),
    }))();
  }
  const { vision, files, model } = await trackerParts;
  return vision.FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetBuffer: model.slice(), delegate: 'CPU' }, runningMode, numFaces: 1 });
}
async function loadLandmarker() {
  landmarker = await makeTracker('VIDEO');
  landmarker.mode = 'VIDEO';
}
// The geometric measurements of a still picture, from a tracker of its own: the live one
// follows the camera from frame to frame, and must not be handed anything else in between.
// Made the first time a warped picture is measured again. null: no face found.
let stillTracker = null;
async function measureStill(picture) {
  if (!stillTracker) stillTracker = makeTracker('IMAGE');
  const face = (await stillTracker).detect(picture).faceLandmarks[0];
  if (!face) return null;
  const pts = new Float32Array(face.length * 3);
  for (let i = 0; i < face.length; i++) { pts[3 * i] = face[i].x * picture.width; pts[3 * i + 1] = face[i].y * picture.height; pts[3 * i + 2] = face[i].z * picture.width; }
  return geometry(pts);
}
async function setMode(mode) {
  if (landmarker.mode !== mode) { await landmarker.setOptions({ runningMode: mode }); landmarker.mode = mode; }
}
function toPixels(result, w, h) {
  const face = result.faceLandmarks && result.faceLandmarks[0];
  if (!face) return null;
  const out = new Float32Array(face.length * 2), deep = new Float32Array(face.length * 3);
  for (let i = 0; i < face.length; i++) {
    out[2 * i] = deep[3 * i] = face[i].x * w;
    out[2 * i + 1] = deep[3 * i + 1] = face[i].y * h;
    deep[3 * i + 2] = face[i].z * w;
  }
  points3 = deep;
  return out;
}
function drawOverlay(w, h) {
  const c = $('overlay');
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  if (!landmarks) return;
  g.beginPath();
  OVAL.forEach((i, k) => (k ? g.lineTo(landmarks[2 * i], landmarks[2 * i + 1]) : g.moveTo(landmarks[2 * i], landmarks[2 * i + 1])));
  g.closePath();
  g.strokeStyle = 'rgba(255,255,255,0.8)';
  g.lineWidth = Math.max(1.5, w / 420);
  g.stroke();
}

// ---- camera ----------------------------------------------------------------------------
async function startCamera() {
  photoSeq++; // a photo still being read gives way
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus(() => T('This browser gives the page no camera access. Use a photo instead.'));
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (err) {
    const none = err.name === 'NotFoundError';
    setStatus(() => (none
      ? T('No camera found. Use a photo instead.')
      : T('The camera is blocked or unavailable here. If you just allowed it, press Start camera again; otherwise use a photo.')));
    return;
  }
  source = 'camera';
  closeCrop();
  $('btnCrop').hidden = true;
  if (photoOriginal) photoOriginal.close();
  photoOriginal = photoCrop = null;
  resetLive();
  const video = $('video');
  video.srcObject = stream;
  await video.play().catch(() => {});
  await setMode('VIDEO');
  $('photo').hidden = true;
  $('idle').hidden = true;
  $('liveBadge').hidden = false;
  $('viewport').classList.add('mirrored');
  $('viewport').classList.remove('photo');
  say($('btnCamera'), () => T('Stop camera'));
  setStatus(() => T('Camera on. Frames stay on this device.'));
  requestAnimationFrame(tick);
}
function stopCamera() {
  if (stream) for (const t of stream.getTracks()) t.stop();
  stream = null;
  $('video').srcObject = null;
  $('liveBadge').hidden = true;
  say($('btnCamera'), () => T('Start camera'));
  if (source === 'camera') {
    source = null;
    landmarks = null;
    drawOverlay($('overlay').width, $('overlay').height);
    $('idle').hidden = false;
    $('btnExplain').disabled = true;
    resetLive();
    setStatus(() => T('Camera off.'));
    sweepMiss();
    sweepPump();
  }
}

async function tick() {
  if (source !== 'camera' || !stream) return;
  const video = $('video'), now = performance.now();
  if (landmarker && video.readyState >= 2 && video.videoWidth && now - lastDetect > 60) {
    lastDetect = now;
    let found = null;
    try { found = toPixels(landmarker.detectForVideo(video, now), video.videoWidth, video.videoHeight); } catch (err) { console.warn(err); setStatus(TRACKING_FAILED); }
    if (found) { landmarks = found; landmarksAt = now; sweepSee(video, found, points3, now); }
    else {
      sweepMiss();
      if (now - landmarksAt > 1200) {
        if (landmarks) { landmarks = null; resetLive(); }
        if (wantExplain) { wantExplain = false; setStatus(() => T('No face in view: nothing to explain. Face the camera and press Explain again.')); }
      }
    }
    drawOverlay(video.videoWidth, video.videoHeight);
    $('btnExplain').disabled = !landmarks || !settled() || heavy > 0;
    if (found && loaded.size) {
      if (wantExplain && settled()) {
        wantExplain = false;
        const bitmap = await createImageBitmap(video).catch(() => null);
        if (bitmap) {
          if (frame) frame.bitmap.close();
          frame = { bitmap, landmarks: found.slice(), points3, from: 'camera', at: new Date() };
          explain();
        }
      } else if (!scoring && !heavy) {
        const queued = sweepTurn();
        if (queued) sweepScore(queued);
        // While the settings one click away are being worked out ahead of time, the live read
        // takes a turn and then rests as long as the turn took, which leaves them half of the models' time.
        else if (!aheadNear() || now - liveAt >= liveRest) {
          scoring = true;
          const seq = liveSeq;
          createImageBitmap(video)
            .then((bitmap) => engine.call('score', { image: bitmap, landmarks: found, ids: [...loaded] }, null, [bitmap]))
            .then((r) => { if (seq === liveSeq && source === 'camera' && landmarks) acceptScores(r.margins, false, r.embeddings); })
            .catch((err) => console.warn(err))
            .finally(() => { scoring = false; liveAt = performance.now(); liveRest = Math.max(250, liveAt - now); });
        }
      }
    }
  }
  requestAnimationFrame(tick);
}

// ---- photo -----------------------------------------------------------------------------
const PHOTO_SIDE = 1600, ORIGINAL_SIDE = 4096; // the longest side the models are given, and of the photo kept for cropping
async function usePhoto(blobOrBitmap, { explain = false } = {}) {
  let bmp;
  try {
    bmp = blobOrBitmap instanceof ImageBitmap ? blobOrBitmap : await createImageBitmap(blobOrBitmap, { imageOrientation: 'from-image' });
  } catch {
    setStatus(() => T('That file could not be read as an image.'));
    return null;
  }
  const mine = ++photoSeq; // a second photo chosen while this one is being read takes over
  stopCamera();
  closeCrop();
  if (Math.max(bmp.width, bmp.height) > ORIGINAL_SIDE) { // a very large picture is kept smaller
    const k = ORIGINAL_SIDE / Math.max(bmp.width, bmp.height), small = document.createElement('canvas');
    small.width = Math.round(bmp.width * k);
    small.height = Math.round(bmp.height * k);
    small.getContext('2d').drawImage(bmp, 0, 0, small.width, small.height);
    bmp.close();
    bmp = await createImageBitmap(small);
    if (mine !== photoSeq) { bmp.close(); return null; }
  }
  if (photoOriginal) photoOriginal.close();
  photoOriginal = bmp;
  photoCrop = null;
  return showPhoto(mine, explain);
}
// Draws the part of the photo in use and reads it: once a photo is chosen, and after each crop.
// explain: go on to explain it, as if the button had been pressed, but without scrolling to the result.
async function showPhoto(mine = ++photoSeq, explain = false) {
  photoExplain = explain ? mine : 0;
  const part = photoCrop || { x: 0, y: 0, w: photoOriginal.width, h: photoOriginal.height };
  const k = Math.min(1, PHOTO_SIDE / Math.max(part.w, part.h));
  const canvas = $('photo');
  canvas.width = Math.round(part.w * k);
  canvas.height = Math.round(part.h * k);
  canvas.getContext('2d').drawImage(photoOriginal, part.x, part.y, part.w, part.h, 0, 0, canvas.width, canvas.height);
  const copy = await createImageBitmap(canvas);
  if (mine !== photoSeq) { copy.close(); return null; }
  if (photoBitmap) photoBitmap.close();
  photoBitmap = copy;
  source = 'photo';
  photoReading = true;
  resetLive();
  canvas.hidden = false;
  $('btnCrop').hidden = false;
  $('idle').hidden = true;
  $('viewport').classList.remove('mirrored');
  $('viewport').classList.add('photo');
  try {
    await trackerReady; // a photo can be chosen before the face tracker has finished loading
    await setMode('IMAGE');
    if (mine !== photoSeq) return null;
    landmarks = toPixels(landmarker.detect(canvas), canvas.width, canvas.height);
  } catch (err) {
    // MediaPipe reads the picture through WebGL, even when the model itself runs on the CPU
    console.error(err);
    landmarks = null;
    photoReading = false;
    $('btnExplain').disabled = true;
    setStatus(TRACKING_FAILED);
    renderLive();
    return null;
  }
  drawOverlay(canvas.width, canvas.height);
  $('btnExplain').disabled = !landmarks || !settled();
  if (!landmarks) { photoReading = false; setStatus(() => T('No face found in that photo. Try one where the face is larger and unobstructed.')); renderLive(); return null; }
  setStatus(() => T('Photo loaded. It stays on this device.'));
  photoReady = mine;
  const margins = await scorePhoto().catch((err) => { photoReading = false; renderLive(); throw err; }); // the read first: the explanation takes far longer
  explainPhotoWhenReady();
  return margins;
}

// ---- cropping a photo ------------------------------------------------------------------
// The photo is shown whole with a box on it. The box is in fractions of the photo, so it does not
// depend on the size it is shown at. Using a crop is the same as choosing a new photo.
let cropRect = null, cropStatus = null; // the box while the editor is open; the status line it replaced
const CROP_MIN = 0.05, CROP_STEP = 0.01, CROP_MARGIN = 16;
const between = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
function paintCrop() {
  const s = $('cropBox').style;
  s.left = cropRect.x * 100 + '%';
  s.top = cropRect.y * 100 + '%';
  s.width = cropRect.w * 100 + '%';
  s.height = cropRect.h * 100 + '%';
}
// the whole photo, as large as the viewport allows with room for the handles
function fitCrop() {
  const v = $('viewport'), a = $('cropArea').style, W = photoOriginal.width, H = photoOriginal.height;
  const k = Math.min((v.clientWidth - 2 * CROP_MARGIN) / W, (v.clientHeight - 2 * CROP_MARGIN) / H);
  a.width = W * k + 'px';
  a.height = H * k + 'px';
  a.left = (v.clientWidth - W * k) / 2 + 'px';
  a.top = (v.clientHeight - H * k) / 2 + 'px';
}
// Where the box starts: on the crop in use; else around the face that was found, with room for
// hair, neck and shoulders; else on the whole photo.
function firstCropBox() {
  const W = photoOriginal.width, H = photoOriginal.height;
  if (photoCrop) return { x: photoCrop.x / W, y: photoCrop.y / H, w: photoCrop.w / W, h: photoCrop.h / H };
  if (!landmarks) return { x: 0, y: 0, w: 1, h: 1 };
  const c = $('photo');
  let x1 = 1, y1 = 1, x2 = 0, y2 = 0;
  for (let i = 0; i < landmarks.length; i += 2) {
    x1 = Math.min(x1, landmarks[i] / c.width); x2 = Math.max(x2, landmarks[i] / c.width);
    y1 = Math.min(y1, landmarks[i + 1] / c.height); y2 = Math.max(y2, landmarks[i + 1] / c.height);
  }
  const w = x2 - x1, h = y2 - y1;
  x1 = between(x1 - 0.8 * w, 0, 1); x2 = between(x2 + 0.8 * w, 0, 1);
  y1 = between(y1 - 0.9 * h, 0, 1); y2 = between(y2 + 0.8 * h, 0, 1);
  return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
}
function openCrop() {
  if (source !== 'photo' || !photoOriginal || cropRect) return;
  const W = photoOriginal.width, H = photoOriginal.height, c = $('cropImage');
  const k = Math.min(1, PHOTO_SIDE / Math.max(W, H));
  c.width = Math.round(W * k);
  c.height = Math.round(H * k);
  c.getContext('2d').drawImage(photoOriginal, 0, 0, c.width, c.height);
  cropRect = firstCropBox();
  $('crop').hidden = false;
  $('btnCrop').hidden = true; // it lies under the editor
  $('controls').hidden = true;
  $('cropControls').hidden = false;
  fitCrop();
  paintCrop();
  cropStatus = statusNow;
  setStatus(() => T('Drag the box or its edges. Drag outside it to draw a new one.'));
  $('cropBox').focus({ preventScroll: true });
}
// use = true reads the photo again with the box as its crop; a box that is the whole photo removes the crop
function closeCrop(use = false) {
  if (!cropRect) return;
  const b = cropRect, W = photoOriginal.width, H = photoOriginal.height;
  cropRect = null;
  $('crop').hidden = true;
  $('btnCrop').hidden = false;
  $('cropControls').hidden = true;
  $('controls').hidden = false;
  const x = Math.round(b.x * W), y = Math.round(b.y * H);
  const next = b.w > 0.995 && b.h > 0.995 ? null : { x, y, w: between(Math.round(b.w * W), 1, W - x), h: between(Math.round(b.h * H), 1, H - y) };
  const same = next && photoCrop ? ['x', 'y', 'w', 'h'].every((k) => next[k] === photoCrop[k]) : next === photoCrop;
  if (use && !same) { photoCrop = next; showPhoto(++photoSeq, true); } else setStatus(cropStatus);
}
function bindCrop() {
  const area = $('cropArea'), box = $('cropBox');
  let drag = null; // { kind: a handle's sides, 'move' or 'new'; px, py: where it began; from: the box then }
  const at = (e) => { const r = area.getBoundingClientRect(); return [between((e.clientX - r.left) / r.width, 0, 1), between((e.clientY - r.top) / r.height, 0, 1)]; };
  area.addEventListener('pointerdown', (e) => {
    if (e.button || !cropRect) return;
    const [px, py] = at(e);
    drag = { kind: e.target.dataset.h || (e.target === box ? 'move' : 'new'), px, py, from: { ...cropRect } };
    area.setPointerCapture(e.pointerId);
    e.preventDefault(); // no text selection or image drag; so the box is focused by hand
    box.focus({ preventScroll: true });
  });
  area.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const [px, py] = at(e), f = drag.from, k = drag.kind;
    let x1 = f.x, y1 = f.y, x2 = f.x + f.w, y2 = f.y + f.h;
    if (k === 'move') {
      const dx = between(px - drag.px, -x1, 1 - x2), dy = between(py - drag.py, -y1, 1 - y2);
      x1 += dx; x2 += dx; y1 += dy; y2 += dy;
    } else if (k === 'new') {
      x1 = Math.min(drag.px, px); x2 = Math.max(drag.px, px);
      y1 = Math.min(drag.py, py); y2 = Math.max(drag.py, py);
    } else {
      if (k.includes('w')) x1 = Math.min(px, x2 - CROP_MIN);
      if (k.includes('e')) x2 = Math.max(px, x1 + CROP_MIN);
      if (k.includes('n')) y1 = Math.min(py, y2 - CROP_MIN);
      if (k.includes('s')) y2 = Math.max(py, y1 + CROP_MIN);
    }
    cropRect = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
    paintCrop();
  });
  const end = () => {
    if (!drag) return;
    // a click outside the box, or a box too small to be meant, changes nothing
    if (drag.kind === 'new' && cropRect && (cropRect.w < CROP_MIN || cropRect.h < CROP_MIN)) { cropRect = drag.from; paintCrop(); }
    drag = null;
  };
  area.addEventListener('pointerup', end);
  area.addEventListener('pointercancel', end);
  box.addEventListener('keydown', (e) => {
    if (!cropRect) return;
    if (e.key === 'Enter') { e.preventDefault(); closeCrop(true); $('btnCrop').focus({ preventScroll: true }); return; }
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!step) return;
    e.preventDefault();
    const b = cropRect, dx = step[0] * CROP_STEP, dy = step[1] * CROP_STEP;
    if (e.shiftKey) { b.w = between(b.w + dx, CROP_MIN, 1 - b.x); b.h = between(b.h + dy, CROP_MIN, 1 - b.y); }
    else { b.x = between(b.x + dx, 0, 1 - b.w); b.y = between(b.y + dy, 0, 1 - b.h); }
    paintCrop();
  });
  const leave = (use) => { closeCrop(use); $('btnCrop').focus({ preventScroll: true }); };
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && cropRect) leave(false); });
  $('btnCrop').addEventListener('click', openCrop);
  $('btnCropApply').addEventListener('click', () => leave(true));
  $('btnCropCancel').addEventListener('click', () => leave(false));
  $('btnCropAll').addEventListener('click', () => { cropRect = { x: 0, y: 0, w: 1, h: 1 }; paintCrop(); $('cropBox').focus({ preventScroll: true }); });
  new ResizeObserver(() => { if (cropRect) fitCrop(); }).observe($('viewport'));
}

async function scorePhoto() {
  if (source !== 'photo' || !landmarks || !loaded.size) return null;
  const seq = liveSeq; // another photo, or the camera, may take over while this one is scored
  const image = await createImageBitmap(photoBitmap);
  const r = await engine.call('score', { image, landmarks, ids: [...loaded] }, null, [image]);
  if (seq === liveSeq && source === 'photo') acceptScores(r.margins, true, r.embeddings);
  return r.margins;
}

// ---- analysis --------------------------------------------------------------------------
const points = (id, dMargin) => dMargin * scorePerMargin(byId[id]);
const combine = (obj, ids) => ids.reduce((s, id) => s + obj[id], 0) / ids.length;
const niceMax = (v) => { const step = v > 60 ? 20 : v > 24 ? 10 : 5; return Math.max(step, Math.ceil(v / step) * step); };

// The frame the analysis runs on gets a picture of its own, apart from the camera view, which
// keeps moving. One tile per frame, so that several frames can sit side by side.
function showFrozen(shots) {
  const host = $('frozenTiles');
  host.replaceChildren();
  for (const shot of shots) {
    const { bitmap, landmarks: lm } = shot;
    const k = Math.min(1, 720 / Math.max(bitmap.width, bitmap.height));
    // the clock as the reader's own settings write it in English, and as Taiwan writes it in Chinese
    const time = () => shot.at.toLocaleTimeString(language() === 'en' ? [] : language(), { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const label = () => (shot.from === 'camera' ? T`Frozen at ${time()}` : T('Photo'));
    const fig = el('figure', { class: 'frozen-tile' }, host);
    const c = el('canvas', { width: Math.round(bitmap.width * k), height: Math.round(bitmap.height * k), role: 'img', 'aria-label': () => (shot.from === 'camera' ? T`Camera frame frozen at ${time()}` : T('The photo being explained')) }, fig);
    const g = c.getContext('2d');
    g.drawImage(bitmap, 0, 0, c.width, c.height);
    g.beginPath();
    OVAL.forEach((i, n) => (n ? g.lineTo(lm[2 * i] * k, lm[2 * i + 1] * k) : g.moveTo(lm[2 * i] * k, lm[2 * i + 1] * k)));
    g.closePath();
    g.strokeStyle = 'rgba(255,255,255,0.8)';
    g.lineWidth = Math.max(1.5, c.width / 420);
    g.stroke();
    const badge = el('p', { class: 'live-badge frozen-badge' }, fig);
    el('span', { class: 'dot' }, badge);
    // two tiles are half as wide: the clock alone, without "Frozen at"
    badge.append(phrase(() => (shots.length > 1 ? (shot.tag === 'A' ? T('Frame A · ') : T('This frame · ')) + (shot.from === 'camera' ? time() : label()) : label())));
  }
  const first = shots[shots.length - 1], camera = first.from === 'camera';
  const several = shots.length > 1;
  say($('frozenTitle'), () => (camera ? (several ? T('Frozen frames') : T('Frozen frame')) : T('Photo being explained')));
  say($('frozenNote'), () => (camera
    ? T('Measured on this frame, not the live picture. Shown as recorded: the mirror image of the preview.')
    : T('Everything below is measured on this photo.')));
  $('frozen').hidden = false;
}

const REGION_LABEL = Object.fromEntries(REGIONS.map((r, i) => [r.id, i]));
function toneStats(stage, map) {
  const c = Object.assign(document.createElement('canvas'), { width: map.grid, height: map.grid });
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(stage, 0, 0, map.grid, map.grid);
  return regionTones(g.getImageData(0, 0, map.grid, map.grid).data, map, REGIONS.length);
}
const measureFace = (pts3, stats) => ({ ...geometry(pts3), ...tones(stats, REGION_LABEL) });

// scroll: bring "What drives the read" into view, as a press of the button does. A photo that
// explains itself leaves the page where it is.
function requestExplain({ scroll = true } = {}) {
  if (source === 'camera') { wantExplain = true; return; }
  if (source === 'photo' && landmarks) {
    photoExplain = 0;
    createImageBitmap(photoBitmap).then((bitmap) => {
      if (frame) frame.bitmap.close();
      frame = { bitmap, landmarks: landmarks.slice(), points3, from: 'photo', at: new Date() };
      explain({ scroll });
    });
  }
}
// A photo the person chose or cropped is explained without a further press, once it has a face
// and every model has loaded or failed. The page's test hooks (lens.scoreImage) do not ask for this.
function explainPhotoWhenReady() {
  if (photoExplain !== photoSeq || photoReady !== photoSeq || source !== 'photo' || !landmarks || !settled()) return;
  requestExplain({ scroll: false });
}

async function explain({ scroll = true } = {}) {
  heavy++;
  aheadReset();
  const ids = cfg.models.map((m) => m.id).filter((id) => loaded.has(id));
  const total = (viewRows ? VIEWS.length : 0) + REGIONS.length + WHAT_IFS.length + (extras ? GLANCE.length : 0);
  let done = 0;
  const baseline = $('baseline').value;
  // regionsBy / occ: region rows and occlusion maps for each way of hiding. This run fills the
  // rows for `main`, the way chosen now; the rest is worked out afterwards (see aheadPlan).
  const mine = (analysis = { ids, baseline, main: baseline, views: {}, viewEmb: {}, whatifs: {}, glance: {}, warps: {}, complete: false,
    regionsBy: Object.fromEntries(BASELINES.map((b) => [b, REGIONS.map(() => null)])), occ: Object.fromEntries(BASELINES.map((b) => [b, {}])) });
  mine.regions = mine.regionsBy[baseline]; // the rows on show
  if (viewRows) viewRows.reset();
  $('progress').hidden = false;
  $('progressBar').style.width = '2%';
  $('btnExplain').disabled = true;
  say($('whyLede'), () => T('Measuring…'));
  $('tally').hidden = true;
  showFrozen(pinned && pinned.shot !== frame ? [pinned.shot, frame] : [frame]);
  $('btnKeepA').disabled = true;
  if (scroll) $('why').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  try {
    const image = await createImageBitmap(frame.bitmap);
    const sections = (viewRows ? ['views', 'regions', 'whatifs'] : ['regions', 'whatifs']).concat(extras ? ['glance'] : []);
    mine.shot = frame;
    const result = await engine.call('explain', { image, landmarks: frame.landmarks, points3: frame.points3, ids, baseline, sections }, (ev) => {
      if (analysis !== mine) return;
      if (ev.type === 'start') {
        mine.base = ev.base;
        mine.crops = ev.crops;
        mine.map = labelRegions(ev.stageLandmarks, cfg.stage.size);
        mine.stage = ev.stage;
        mine.extra = frameExtras(frame.points3, ev.stage, mine.map, ev.base);
        faceMap.setFrame(ev.stage, mine.map, false);
        for (const id of ids) {
          const m = byId[id], cam = ev.base[id].cam, n = cam.length;
          ui.cams[id].setFrame(ev.stage, ev.crops[id]);
          ui.cams[id].setMap('cam', Array.from(cam, (v) => points(id, v / n)), m.camSize, false, readScore(m, ev.base[id].margin));
        }
        aheadPlan(mine);
        showBaseline($('baseline').value); // changed since the run started
      } else if (ev.type === 'view') {
        mine.views[ev.id] = ev.margins;
        if (ev.embedding) mine.viewEmb[ev.id] = ev.embedding;
        if (ev.thumb) { viewRows.setThumb(ev.id, ev.thumb); ev.thumb.close(); }
        done++;
      } else if (ev.type === 'region') {
        mine.regionsBy[mine.main][ev.index] = editEntry(mine, ev.effects, ev.embedding, -1);
        done++;
      } else if (ev.type === 'whatif') {
        mine.whatifs[ev.id] = editEntry(mine, ev.deltas, ev.embedding, 1);
        done++;
      } else if (ev.type === 'glance') {
        mine.glance[ev.px] = readsOf(mine, ev.margins, ev.embedding);
        done++;
      }
      $('progressBar').style.width = Math.round((done / total) * 100) + '%';
      renderAnalysis();
    }, [image]);
    if (analysis === mine) {
      mine.complete = true;
      mine.ms = result.ms;
      renderAnalysis();
      aheadPump(); // the main results are drawn: now the settings nobody has opened yet
    }
  } catch (err) {
    if (!err.cancelled) {
      console.error(err);
      if (analysis === mine) {
        mine.failed = true;
        aheadReset();
        rich($('whyLede'), () => T`The analysis failed: ${err.message}. What is shown below may be incomplete; explain another frame.`);
        say($('toggleCaption'), () => T('The analysis failed: explain another frame.'));
        $('toggleResult').classList.remove('busy');
        for (const id of ids) ui.cams[id].failed();
      }
    }
  } finally {
    heavy--;
    sweepPump();
    if (analysis === mine) $('progress').hidden = true;
    $('btnKeepA').disabled = !(analysis && analysis.complete) || (pinned && pinned.of === analysis);
    $('btnExplain').disabled = !landmarks || !settled() || heavy > 0;
  }
}

// One isolation view for one tab: calibrated log-odds of "female", with that view's reference.
// A model that cannot tell benchmark women from men on a view is "weak" there and is left out
// of the combined read (tools/calibrate_views.py decides, by AUC).
function viewRead(viewId, which) {
  const ref = cfg.views && cfg.views.views[viewId];
  if (!ref) return null;
  const margins = analysis && analysis.views[viewId];
  const logOdds = (id) => ref.models[id].a * margins[id] + ref.models[id].b;
  if (which === 'stacked') { // the stacked model given the view: the three outputs on it and CLIP's embedding of it
    const p = cfg.stack && cfg.parts && cfg.parts.views[viewId] && cfg.parts.views[viewId].stacked;
    if (!p) return null;
    const e = analysis && analysis.viewEmb && analysis.viewEmb[viewId];
    const score = margins && e ? stackedScore(cfg.stack, margins, e) : null;
    return { ref: p, auc: p.auc, weak: p.auc < cfg.views.minAuc, value: score == null ? null : p.a * score + p.b };
  }
  if (which !== 'combined') {
    const r = ref.models[which];
    return { ref: r, auc: r.auc, weak: r.auc < cfg.views.minAuc, value: margins && which in margins ? logOdds(which) : null };
  }
  const uses = ref.combined.uses;
  const ok = margins && uses.length && uses.every((id) => id in margins);
  return { ref: ref.combined, auc: ref.combined.auc, weak: !uses.length, value: ok ? uses.reduce((s, id) => s + logOdds(id), 0) / uses.length : null };
}

// The part classifier (tools/fit_parts.py): a small model trained for each part, on CLIP's
// embedding of the view. It is apart from the tabs: the rows can show it alone, or added to the
// read of whichever tab is chosen (a two-input model fitted for that tab and view). Curves, AUCs
// and noise come from benchmark faces left out of the fit that reads them.
const PART_MODES = ['off', 'added', 'alone'];
const partModeLabel = (id) => (id === 'off' ? T('Off') : id === 'alone' ? T('Alone') : T`Added to ${tabName()}`);
function probeRead(viewId) {
  const p = cfg.parts && cfg.parts.views[viewId];
  if (!p) return null;
  const e = analysis && analysis.viewEmb && analysis.viewEmb[viewId];
  let value = null;
  if (e) {
    const w = p.probe.w;
    let norm = 0, t = 0;
    for (let i = 0; i < w.length; i++) { norm += e[i] * e[i]; t += w[i] * e[i]; }
    value = t / Math.sqrt(norm) + p.probe.b;
  }
  return { ref: p.probe, auc: p.probe.aucTest ?? p.probe.auc, weak: false, value }; // aucTest: on the same faces as the other reads' AUC
}
function addedRead(viewId, tab) {
  const p = cfg.parts && cfg.parts.views[viewId], k = p && p.added && p.added[tab];
  if (!k) return null;
  const t = viewRead(viewId, tab), q = probeRead(viewId);
  const ok = t && t.value != null && q.value != null;
  return { ref: k, auc: k.auc, weak: false, value: ok ? k.w[0] * t.value + k.w[1] * q.value + k.b : null };
}
// The tabs: every section that reads the models follows the one chosen.
const VIEW_TABS = () => ['combined', ...(cfg.stack ? ['stacked'] : []), ...cfg.models.map((m) => m.id)];
const tabLabel = (id) => (id === 'combined' ? T('Averaged') : id === 'stacked' ? T('Stacked') : byId[id].short);
const tabName = () => tabLabel(view);
// What a part's row shows: the tab's read, with the part classifier added to it or in its place if asked.
const shownViewRead = (viewId) => (partMode === 'alone' ? probeRead(viewId) : partMode === 'added' ? addedRead(viewId, view) : null) || viewRead(viewId, view) || viewRead(viewId, 'combined');
const shownViewName = () => (!cfg.parts || partMode === 'off' ? tabName() : partMode === 'alone' ? T('Part classifier') : T`${tabName()} + part classifier`);
function showViewChoice() {
  if (viewRows) for (const v of VIEWS) viewRows.update(v.id, shownViewRead(v.id));
  if (cfg.parts) {
    const k = cfg.parts, n = (v) => v.toFixed(2);
    $('partsTag').hidden = !(k.preliminary && (partMode !== 'off' || view === 'stacked'));
    const add = $('partTabs').children[1];
    if (add) say(add, () => partModeLabel('added')); // names the tab it adds to
    rich($('partsStackedNote'),
      T`The part classifier is a small model trained for each part, on ${byId[k.embedding].short}'s embedding of the cut-out, from ${k.faces.probe.toLocaleString('en')} benchmark faces. It is separate from the tabs: it can be added to the read of the tab chosen, or shown alone. ` +
      T`Mean AUC over the ${VIEWS.length} views, on faces left out of each fit: ${tabName()} ${n(k.meanAuc[view])}, with the part classifier added ${n(k.meanAuc.added[view])}; the part classifier alone ${n(k.meanAuc.probe)}. ` +
      (k.preliminary ? T('Preliminary: more faces are still being measured, so these fits and figures will change. ') : '') +
      T('A higher AUC means the part is told apart more often, not that the read is closer to how people see it. ') +
      T('On small parts such as the mouth the part classifier moves more between captures of one face than the averaged read does; the tooltip of each row has the figures.'));
  }
  drawToggle();
  drawWarp();
  drawWarpRows();
  if (!analysis) drawGlance(null);
}

function describeParts() {
  const tabs = $('partTabs');
  for (const id of PART_MODES) {
    const b = el('button', { type: 'button', 'aria-pressed': String(id === partMode), text: () => partModeLabel(id) }, tabs);
    b.addEventListener('click', () => {
      partMode = id;
      for (const x of tabs.children) x.setAttribute('aria-pressed', String(x === b));
      showViewChoice();
    });
  }
  $('partKinds').hidden = false;
  $('partsStackedNote').hidden = false;
  showViewChoice();
}

function describeView(key) {
  const v = VIEWS.find((x) => x.id === key), ref = cfg.views.views[key];
  const c = viewRead(key, 'combined'), top = shownViewRead(key), name = shownViewName();
  const lines = [{ title: T(v.name) }];
  const line = (label, r, note = '') => ({ label: `${label} · AUC ${r.auc.toFixed(2)}${note}`, value: r.value == null ? '·' : asRead(r.value) });
  // the read on show comes first, with its two shares; then every other read of the same part
  if (top.value == null) lines.push({ dim: c.weak && partMode === 'off' ? T('No model can tell benchmark women from men on this view') : T('Explain a frame to read this part') });
  else lines.push(line(name, top), { label: T('Benchmark women below this'), value: pct(shareBelow(top.ref.female, top.value)) }, { label: T('Benchmark men below this'), value: pct(shareBelow(top.ref.male, top.value)) });
  const others = [[T('Averaged'), c], ...(cfg.stack ? [[T('Stacked'), viewRead(key, 'stacked')]] : []),
    ...cfg.models.map((m) => [m.short, viewRead(key, m.id), ref.combined.uses.includes(m.id) ? '' : T(', not used')]),
    ...(cfg.parts ? [[T('Part classifier'), probeRead(key)], [T`${tabName()} + part classifier`, addedRead(key, view)]] : [])];
  for (const [label, r, note] of others) if (r && label !== name) lines.push(line(label, r, note));
  // how far the two shares of the read on show move between captures of one face, in percentage points
  const wobble = (n) => T`${Math.round(Math.max(n.amongWomen, n.amongMen))} · ${Math.round(Math.max(n.amongWomen90, n.amongMen90))} points`;
  const noise = top.ref.retest ? top.ref : top === c || (partMode === 'off' && view === 'combined') ? ref : null;
  if (noise && noise.retest) lines.push({ label: T('Re-capture noise, typical · 1 in 10'), value: wobble(noise.retest) });
  if (noise && noise.mirror) lines.push({ label: T('Mirror-image noise, typical · 1 in 10'), value: wobble(noise.mirror) });
  return lines;
}

function valuesFor(entry) {
  if (!entry) return null;
  return view === 'combined' ? combine(entry, analysis.ids) : entry[view] ?? null;
}
// Every tab's read of the explained frame after an edit: `margins` are the edited frame's raw
// outputs and `embedding` CLIP's embedding of it (the frame's own where the edit did not reach
// CLIP's input). Stacked is null unless every model the stack was fitted on is in.
function readsOf(a, margins, embedding) {
  const reads = Object.fromEntries(a.ids.map((id) => [id, readScore(byId[id], margins[id])]));
  const e = cfg.stack && a.base[cfg.stack.embedding];
  return { ...reads, combined: combine(reads, a.ids), stacked: cfg.stack ? stackedScore(cfg.stack, margins, embedding || (e && e.embedding)) : null };
}
const baseReads = (a) => readsOf(a, Object.fromEntries(a.ids.map((id) => [id, a.base[id].margin])), null);
// One row of the region or what-if charts, in points per model, plus the stacked read's.
// `change` is each model's raw output lost (sign -1) or gained (sign +1) under the edit.
function editEntry(a, change, embedding, sign) {
  const e = Object.fromEntries(a.ids.map((id) => [id, points(id, change[id])]));
  const whole = baseReads(a).stacked, edited = readsOf(a, Object.fromEntries(a.ids.map((id) => [id, a.base[id].margin + sign * change[id]])), embedding).stacked;
  e.stacked = whole == null || edited == null ? null : sign * (edited - whole);
  return e;
}

// What hiding each region costs benchmark faces, for the tab on show: { regionId: { female, male } }, or null.
function regionRefs() {
  if (view === 'stacked') return (cfg.readReference && cfg.readReference.regions && cfg.readReference.regions.stacked) || null;
  return cfg.regionReference ? Object.fromEntries(REGIONS.map((r) => [r.id, cfg.regionReference.regions[r.id][view]])) : null;
}

function renderAnalysis() {
  const a = analysis;
  if (!a) return;
  renderExtras(a);
  syncToggles(a);
  syncWarp(a);
  // one scale for every tab, so switching models compares like with like
  let rMax = 0, wMax = 0;
  for (const e of a.regions) if (e) rMax = Math.max(rMax, Math.abs(combine(e, a.ids)), Math.abs(e.stacked ?? 0), ...a.ids.map((id) => Math.abs(e[id])));
  for (const e of Object.values(a.whatifs)) wMax = Math.max(wMax, Math.abs(combine(e, a.ids)), Math.abs(e.stacked ?? 0), ...a.ids.map((id) => Math.abs(e[id])));
  rMax = niceMax(rMax);
  wMax = niceMax(wMax);
  const rv = {}, wv = {};
  REGIONS.forEach((r, i) => { rv[r.id] = valuesFor(a.regions[i]); });
  for (const w of WHAT_IFS) wv[w.id] = valuesFor(a.whatifs[w.id]);
  // reference ticks: what hiding the same region costs the median benchmark woman and man
  const refs = a.baseline === 'blur' ? regionRefs() : null;
  const median = (group) => Object.fromEntries(REGIONS.map((r) => [r.id, refs[r.id][group][2]]));
  const marks = refs ? { female: median('female'), male: median('male') } : null;
  $('markNote').hidden = !marks;
  regionRows.update(rv, rMax, marks);
  whatifRows.update(wv, wMax);
  showViewChoice();
  if (a.map) {
    faceMap.setEffects(REGIONS.map((r) => rv[r.id] ?? 0), rMax);
    faceMap.setOutline(view !== 'combined' && a.crops && a.crops[view] ? { box: cropBox(a.crops[view], byId[view].inputSize), label: T`${byId[view].short} sees this` } : null);
  }
  if (a.complete) {
    if (a.regions.every(Boolean)) { // not yet, straight after choosing the other way of hiding regions
      const ranked = REGIONS.map((r, i) => ({ r, v: combine(a.regions[i], a.ids) })).sort((x, y) => Math.abs(y.v) - Math.abs(x.v));
      regionRows.order(ranked.map((x) => x.r.id));
    }
    const baseScore = combine(Object.fromEntries(a.ids.map((id) => [id, readScore(byId[id], a.base[id].margin)])), a.ids);
    let text = T`Whole frame: ${hi(signed(baseScore))}, above ${hi(pct(shareBelow(cfg.ensemble.reference.female, baseScore)))} of benchmark women and ${hi(pct(shareBelow(cfg.ensemble.reference.male, baseScore)))} of men.`;
    // the combined curves are for all the models together
    if (a.ids.length < cfg.models.length) {
      text = (a.ids.length === 1
        ? T`Only ${a.ids.length} of ${cfg.models.length} models loaded: averaged numbers below come from that one, while the benchmark ranks beside them assume all ${cfg.models.length}. Reload the page to get the rest.`
        : T`Only ${a.ids.length} of ${cfg.models.length} models loaded: averaged numbers below come from those, while the benchmark ranks beside them assume all ${cfg.models.length}. Reload the page to get the rest.`) + '\n' + text;
    } else if (cfg.second) text += T` Among ${T(cfg.second.about)}: above ${hi(pct(shareBelow(cfg.second.reference.female, baseScore)))} and ${hi(pct(shareBelow(cfg.second.reference.male, baseScore)))}.`;
    const st = frameStacked(a);
    if (st != null) text += T` Stacked read: ${hi(signed(st))}, above ${hi(pct(shareBelow(cfg.stack.reference.female, st)))} and ${hi(pct(shareBelow(cfg.stack.reference.male, st)))}.`;
    if (viewRows) {
      // Rank the parts by where they fall in the benchmark as a whole (women and men weighted
      // equally), and skip views that tell the models nothing.
      const parts = VIEWS.map((v) => ({ v, r: viewRead(v.id, 'combined') }))
        .filter((x) => x.r && x.r.value != null && !x.r.weak)
        .map((x) => ({ ...x, f: shareBelow(x.r.ref.female, x.r.value), m: shareBelow(x.r.ref.male, x.r.value) }))
        .sort((x, y) => x.f + x.m - (y.f + y.m));
      if (parts.length) {
        const low = parts[0], high = parts[parts.length - 1];
        const name = (x) => { const n = T(x.v.name); return n.charAt(0).toLowerCase() + n.slice(1); };
        const far = (share) => share < 0.005 || share > 0.995;
        const above = (share, women) => (share < 0.005 ? (women ? T`${hi(T('below nearly all'))} women` : T`${hi(T('below nearly all'))} men`)
          : share > 0.995 ? (women ? T`${hi(T('above nearly all'))} women` : T`${hi(T('above nearly all'))} men`)
          : women ? T`above ${hi(pct(share))} of women` : T`above ${hi(pct(share))} of men`);
        // "above 28% of women and 60% of men": one "above" serves both, unless either is at an extreme
        const rank = (x) => (far(x.f) || far(x.m) ? T`${above(x.f, true)} and ${above(x.m, false)}` : T`above ${hi(pct(x.f))} of women and ${hi(pct(x.m))} of men`);
        text += '\n' + T`Reads most male on its own: ${hi(name(low))}, ${hi(asRead(low.r.value))}, ${rank(low)}.`;
        if (high !== low) text += '\n' + T`Reads most female on its own: ${hi(name(high))}, ${hi(asRead(high.r.value))}, ${rank(high)}.`;
        // Any face has some parts that read more male than most women, or more female than most
        // men. Count them, and put the count beside the median benchmark woman's and man's.
        const q = cfg.views.quarter / 100, most = 100 - cfg.views.quarter + '%', lw = cfg.views.lowAmongWomen, hm = cfg.views.highAmongMen;
        const cells = {
          tallyCaption: T`How many of the ${parts.length} parts stand out`,
          tallyLowLabel: T`read more male than ${most} of benchmark women`,
          tallyHighLabel: T`read more female than ${most} of benchmark men`,
          tallyLow: parts.filter((x) => x.f < q).length, tallyLowF: lw.medianFemale, tallyLowM: lw.medianMale,
          tallyHigh: parts.filter((x) => x.m > 1 - q).length, tallyHighF: hm.medianFemale, tallyHighM: hm.medianMale,
        };
        for (const [id, value] of Object.entries(cells)) $(id).textContent = value;
        a.tally = { partsCounted: parts.length, moreMaleThanMostWomen: cells.tallyLow, moreFemaleThanMostMen: cells.tallyHigh, share: (100 - cfg.views.quarter) / 100 };
        $('tally').hidden = false;
      }
    }
    rich($('whyLede'), text);
    buildTable();
  }
}

function describeRegion(index) {
  const a = analysis;
  if (!a || index < 0 || !a.regions[index]) return index >= 0 ? [{ title: T(REGIONS[index].name) }, { dim: a && a.base ? T('Still measuring this region') : T('Explain a frame to measure this region') }] : null;
  const e = a.regions[index], c = combine(e, a.ids);
  return [
    { title: `${T(REGIONS[index].name)} · ${Math.abs(c) < 0.5 ? T('no effect') : c > 0 ? T('pushes female') : T('pushes male')}` },
    { label: T('Averaged'), value: signed(c, 1) },
    ...(e.stacked == null ? [] : [{ label: T('Stacked'), value: signed(e.stacked, 1) }]),
    ...a.ids.map((id) => ({ label: byId[id].short, value: signed(e[id], 1) })),
    { dim: T('Points the score loses when this region is hidden') },
    ...(a.baseline === 'blur' && regionRefs() ? (() => {
      const q = regionRefs()[REGIONS[index].id], of = view === 'combined' ? T('averaged') : tabName();
      const half = (g) => T`${signed(q[g][2], 1)} (${signed(q[g][1], 1)} to ${signed(q[g][3], 1)})`;
      return [{ label: T`Median benchmark woman, ${of}`, value: half('female') }, { label: T`Median benchmark man, ${of}`, value: half('male') }, { dim: T`In brackets: the middle half of that group (${cfg.regionReference.women} women, ${cfg.regionReference.men} men)` }];
    })() : []),
  ];
}
function describeWhatIf(key) {
  const a = analysis, w = WHAT_IFS.find((x) => x.id === key);
  if (!a || !a.whatifs[key]) return [{ title: T(w.name) }, { dim: T('Explain a frame to run this test') }];
  const e = a.whatifs[key];
  return [
    { title: T(w.name) },
    { label: T('Averaged'), value: signed(combine(e, a.ids), 1) },
    ...(e.stacked == null ? [] : [{ label: T('Stacked'), value: signed(e.stacked, 1) }]),
    ...a.ids.map((id) => ({ label: byId[id].short, value: signed(e[id], 1) })),
    { dim: T('Change in score, in points') },
  ];
}

function buildTable() {
  const a = analysis, wrap = $('tableWrap');
  const table = el('table');
  const head = el('tr', {}, el('thead', {}, table));
  const st = cfg.stack ? ['stacked'] : [];
  for (const h of ['', T('Averaged'), ...st.map(() => T('Stacked')), ...a.ids.map((id) => byId[id].short)]) el('th', { text: h }, head);
  const body = el('tbody', {}, table);
  const line = (name, e) => {
    const tr = el('tr', {}, body);
    el('td', { text: name }, tr);
    el('td', { text: signed(combine(e, a.ids), 1) }, tr);
    for (const k of st) el('td', { text: e[k] == null ? '·' : signed(e[k], 1) }, tr);
    for (const id of a.ids) el('td', { text: signed(e[id], 1) }, tr);
  };
  const sep = (text) => el('td', { colspan: String(2 + st.length + a.ids.length), text }, el('tr', { class: 'sep' }, body));
  sep(T('Frame score'));
  line(T('This frame'), baseReads(a));
  if (viewRows) {
    sep(T('Each part on its own (read; share of benchmark women / men it ranks above)'));
    for (const v of VIEWS) {
      const tr = el('tr', {}, body);
      el('td', { text: T(v.name) }, tr);
      for (const which of ['combined', ...st, ...a.ids]) {
        const r = viewRead(v.id, which);
        el('td', { text: !r || r.value == null || r.weak ? '·' : `${asRead(r.value)}; ${pct(shareBelow(r.ref.female, r.value))} / ${pct(shareBelow(r.ref.male, r.value))}` }, tr);
      }
    }
  }
  sep(a.baseline === 'blur' ? T('Region contributions (points lost when hidden by blurring)') : T('Region contributions (points lost when hidden by a flat colour)'));
  REGIONS.forEach((r, i) => { if (a.regions[i]) line(T(r.name), a.regions[i]); });
  sep(T('What-if tests (change in points)'));
  for (const w of WHAT_IFS) if (a.whatifs[w.id]) line(T(w.name), a.whatifs[w.id]);
  wrap.replaceChildren(table);
}

function exportAnalysis() {
  const a = analysis;
  if (!a || !a.complete) return { note: 'Explain a frame first' };
  return {
    scale: 'read score: -100 = median benchmark man, +100 = median benchmark woman',
    baseline: a.baseline,
    frame: Object.fromEntries(a.ids.map((id) => [id, { margin: a.base[id].margin, score: readScore(byId[id], a.base[id].margin), pFemale: probability(byId[id], a.base[id].margin), cam: Array.from(a.base[id].cam) }])),
    combined: ((s) => ({ score: s, models: a.ids, evenPoint: cfg.ensemble.even, aboveShareOfWomen: shareBelow(cfg.ensemble.reference.female, s), aboveShareOfMen: shareBelow(cfg.ensemble.reference.male, s),
      secondSource: cfg.second ? { name: cfg.second.name, aboveShareOfWomen: shareBelow(cfg.second.reference.female, s), aboveShareOfMen: shareBelow(cfg.second.reference.male, s) } : null }))(combine(Object.fromEntries(a.ids.map((id) => [id, readScore(byId[id], a.base[id].margin)])), a.ids)),
    stacked: ((s) => (s == null ? null : { score: s, aboveShareOfWomen: shareBelow(cfg.stack.reference.female, s), aboveShareOfMen: shareBelow(cfg.stack.reference.male, s) }))(frameStacked(a)),
    views: viewRows ? Object.fromEntries(VIEWS.map((v) => {
      const put = (r) => (!r || r.value == null ? null : { logOdds: r.value, pFemale: 1 / (1 + Math.exp(-r.value)), aboveShareOfWomen: shareBelow(r.ref.female, r.value), aboveShareOfMen: shareBelow(r.ref.male, r.value), auc: r.auc, used: !r.weak });
      const tabs = ['combined', ...(cfg.stack ? ['stacked'] : []), ...a.ids];
      return [v.id, { ...Object.fromEntries(tabs.map((t) => [t, put(viewRead(v.id, t))])),
        ...(cfg.parts ? { partClassifier: put(probeRead(v.id)), withPartClassifier: Object.fromEntries(tabs.map((t) => [t, put(addedRead(v.id, t))])) } : {}) }];
    })) : null,
    partsThatStandOut: a.tally || null,
    ...exportExtras(a),
    viewMargins: a.views,
    regions: Object.fromEntries(REGIONS.map((r, i) => [r.id, a.regions[i]])),
    whatIfs: a.whatifs,
  };
}

// ---- work done ahead of time ---------------------------------------------------------------
// Two settings need the models again: the occlusion check under each heat map, and the way
// regions are hidden. Once the main analysis is drawn, both are worked out in the background for
// every choice, so that choosing one shows it at once. So is the table of measurements moved
// one step each way ("warps"), which is on show without a choice. The engine lets anything the reader is
// waiting for go first (engine.js, "two lanes"), so none of this delays the analysis, a toggled
// picture or the sweep. A choice made before its result is ready is run at once, ahead of the rest.
const BASELINES = ['blur', 'flat'];
const ahead = { of: null, list: [], running: new Set() }; // running: the tasks going on in the background
function aheadReset() { ahead.of = null; ahead.list = []; ahead.running = new Set(); }
// The lanes a task keeps busy: an occlusion map, its own model's; the region rows, every model's.
const laneOf = (id) => (engineInfo && engineInfo.lanes && engineInfo.lanes[id]) || 0;
const aheadLanes = (t, a) => (t.kind === 'occ' ? [laneOf(t.id)] : a.ids.map(laneOf));
const WARP_STEP = 1; // the table moves each measurement by this many standard deviations among benchmark faces, each way
function aheadPlan(a) {
  const light = [...a.ids].sort((x, y) => byId[x].inputSize - byId[y].inputSize); // quickest model first
  ahead.of = a;
  ahead.running = new Set();
  ahead.list = BASELINES.flatMap((b) => [{ kind: 'regions', baseline: b }, ...light.map((id) => ({ kind: 'occ', baseline: b, id }))])
    .filter((t) => !(t.kind === 'regions' && t.baseline === a.main)) // the analysis itself fills those rows
    .map((t) => ({ ...t, state: 'waiting' }));
  if (canWarp(a)) ahead.list.push({ kind: 'warps', state: 'waiting' });
}
// What comes first: 0, whatever belongs to the way of hiding now chosen (one click away, or on
// show); 1, the region rows for the other way (one click away); 2, its occlusion maps (two clicks).
// The table of warps comes between: on show, but further down the page than the rest.
const aheadRank = (t, a) => (t.kind === 'warps' ? 0.5 : t.baseline === a.baseline ? 0 : t.kind === 'regions' ? 1 : 2);
const aheadOpen = (t) => t.state === 'waiting' || t.state === 'running';
const aheadNear = () => !!ahead.of && ahead.of === analysis && ahead.list.some((t) => aheadOpen(t) && aheadRank(t, ahead.of) < 2);
function aheadPump() {
  const a = ahead.of;
  if (!a || a !== analysis || !a.complete) return;
  for (const t of ahead.list) {
    if (!t.wanted || t.state !== 'waiting') continue;
    t.wanted = false; // asked for during the analysis: now, unless the reader has since moved to the other way of hiding
    if (t.baseline === a.baseline) aheadRun(t, false);
  }
  // In order of rank, each task as soon as the lanes it needs are free: maps for models on
  // different runners are made at the same time. A task that has to wait keeps its lanes, so
  // that nothing ranked below it can get in its way.
  const busy = new Set();
  for (const t of ahead.running) for (const l of aheadLanes(t, a)) busy.add(l);
  for (const t of ahead.list.filter((x) => x.state === 'waiting').sort((x, y) => aheadRank(x, a) - aheadRank(y, a))) {
    const lanes = aheadLanes(t, a), free = lanes.every((l) => !busy.has(l));
    for (const l of lanes) busy.add(l);
    if (free) aheadRun(t, true);
  }
}
// quietly: in the background lane. Otherwise the reader is waiting for it.
function aheadRun(t, quietly) {
  const a = ahead.of, current = () => ahead.of === a, shown = () => analysis === a && a.baseline === t.baseline;
  t.state = 'running';
  if (quietly) ahead.running.add(t);
  if (t.kind === 'occ' && shown() && !a.occ[t.baseline][t.id]) ui.cams[t.id].clearMap('occ'); // a retry: no longer "failed"
  const end = (ok) => {
    if (!current()) return;
    t.state = ok ? 'done' : 'failed';
    ahead.running.delete(t);
    aheadPump();
  };
  if (t.kind === 'warps') {
    const items = warpItems(a);
    engine.call('warps', { items: items.map(({ measure, target }) => ({ measure, target })), ahead: quietly }, (ev) => {
      if (!current()) return;
      (a.warps[ev.measure] ||= {})[items[ev.index].end] = warpEntry(a, ev, items[ev.index].target);
      if (analysis === a) drawWarpRows();
    })
      .then(() => end(true))
      .catch((err) => { if (!err.cancelled) console.error(err); end(false); });
  } else if (t.kind === 'occ') {
    const grid = OCCLUSION_GRID[t.id], panel = ui.cams[t.id];
    const put = (map, partial) => {
      const m = (a.occ[t.baseline][t.id] = { values: Array.from(map, (v) => points(t.id, v)), grid, partial });
      if (shown()) panel.setMap('occ', m.values, grid, partial);
    };
    engine.call('occlusion', { id: t.id, grid, baseline: t.baseline, ahead: quietly }, (ev) => { if (current() && ev.map) put(ev.map, true); })
      .then((r) => { if (current()) put(r.map, false); end(true); })
      .catch((err) => {
        if (!err.cancelled) console.error(err);
        if (current()) { delete a.occ[t.baseline][t.id]; if (shown()) panel.failed(); }
        end(false);
      });
  } else {
    engine.call('regions', { baseline: t.baseline, ahead: quietly }, (ev) => {
      if (!current()) return;
      a.regionsBy[t.baseline][ev.index] = editEntry(a, ev.effects, ev.embedding, -1);
      if (shown()) renderAnalysis();
    })
      .then(() => { end(true); if (current() && shown()) renderAnalysis(); })
      .catch((err) => { if (!err.cancelled) console.error(err); end(false); });
  }
}
// The reader has chosen something. If it is still waiting its turn, it goes now; during the
// analysis itself it goes first once the analysis is done, which nothing is allowed to slow down.
function aheadWant(kind, baseline, id) {
  const a = ahead.of;
  if (!a || a !== analysis) return;
  const t = ahead.list.find((x) => x.kind === kind && x.baseline === baseline && x.id === id);
  if (!t || (t.state !== 'waiting' && t.state !== 'failed')) return;
  if (!a.complete) { t.state = 'waiting'; t.wanted = true; return; }
  aheadRun(t, false);
}
// "Hide regions by": show what there is for that way of hiding, and fetch the rest first.
function showBaseline(b) {
  const a = analysis;
  if (!a || !a.base || a.baseline === b) return; // before the first frame, the next analysis reads the setting
  a.baseline = b;
  a.regions = a.regionsBy[b];
  for (const id of a.ids) {
    const m = a.occ[b][id], panel = ui.cams[id];
    if (m) panel.setMap('occ', m.values, m.grid, m.partial);
    else if (ahead.list.some((t) => t.kind === 'occ' && t.baseline === b && t.id === id && t.state === 'failed')) panel.failed();
    else panel.clearMap('occ');
  }
  aheadWant('regions', b);
  for (const id of a.ids) if (ui.cams[id].kind() === 'occ') aheadWant('occ', b, id);
  renderAnalysis();
}

// ---- measurements, concepts, human-rated scale, glance test, comparison, sweep -----------
// Reference data: models/extras.json, written by tools/fit_extras.py. Without it these parts stay hidden.
let extras = null, pinned = null;
let ratingRows, measureRows, conceptRows, glanceChart, sweepChart;
const sweep = { on: false, samples: [], started: 0, lastKept: 0, turns: 0, run: 0, now: null, lost: [], ended: null }; // ended: why it stopped, as a function that says it
const fmtMeasure = (v) => (Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3)).replace('-', '−'); // (tones can be negative)
const fmtConcept = (v) => signed(v, 2);
const fmtRating = (v) => v.toFixed(0);

// What can be read off one frame at once: measurements from the landmarks and the aligned
// picture, concept scores and the human-rated scale from the image-text model's embedding.
function frameExtras(pts3, stage, map, base) {
  const out = { measures: null, concepts: null, rating: null };
  if (!extras) return out;
  if (pts3) out.measures = measureFace(pts3, toneStats(stage, map));
  const clip = Object.values(base).find((b) => b.embedding);
  if (clip) {
    const e = clip.embedding;
    let norm = 0;
    for (const v of e) norm += v * v;
    norm = Math.sqrt(norm);
    const dot = (w) => { let t = 0; for (let i = 0; i < e.length; i++) t += e[i] * w[i]; return t / norm; };
    out.concepts = Object.fromEntries(extras.concepts.items.map((c) => [c.id, extras.concepts.scale * dot(c.direction)]));
    if (extras.rating) out.rating = Math.min(100, Math.max(0, dot(extras.rating.w) + extras.rating.b));
  }
  return out;
}

// The measurements through one linear model: log-odds of "female" and each measurement's share of it.
function measuresModel(measures) {
  const m = extras.measures.model, pulls = {};
  let logOdds = m.b;
  m.ids.forEach((id, j) => {
    pulls[id] = (m.w[j] * ((measures[id] ?? m.fill[j]) - m.mean[j])) / m.sd[j];
    logOdds += pulls[id];
  });
  return { logOdds, pulls };
}

function buildExtrasUI() {
  $('sweep').hidden = false;
  sweepChart = createSweepChart($('sweepChart'), { trusted: extras && extras.yawTrusted });
  $('btnSweep').addEventListener('click', () => toggleSweep());
  $('btnSweepClear').addEventListener('click', () => { sweepClear(); sweepRefresh(); });
  setInterval(() => {
    const now = performance.now();
    if (sweep.on) {
      if (source !== 'camera') toggleSweep(() => T('the camera was turned off'));
      else if (now - sweep.started > SWEEP_LIMIT) toggleSweep(() => T`it had run for ${Math.round(SWEEP_LIMIT / 1000)} seconds`);
      else if (sweep.samples.length >= 12 && now - sweep.lastKept > SWEEP_IDLE) toggleSweep(() => T`no new angle was added for ${Math.round(SWEEP_IDLE / 1000)} seconds`);
    }
    $('btnSweep').disabled = source !== 'camera' || !settled();
    if (!sweep.on && !sweep.samples.length) sweepStatus();
  }, 400);
  $('btnKeepA').addEventListener('click', keepAsA);
  $('btnDropA').addEventListener('click', dropA);
  $('compareAll').addEventListener('change', () => renderCompare(analysis));
  if (!extras) return;
  // how far a read at an angle can be trusted, how far the tracker follows, how well the angle is known
  const span = (v) => { const lo = Math.min(...v), hi = Math.max(...v); return pct(lo) === pct(hi) ? pct(lo) : T`${pct(lo)} to ${pct(hi)}`; };
  const y = extras.yaw.filter((b) => b.women + b.men >= 10), near = y.filter((b) => b.to <= 30).map((b) => b.correct), far = y.filter((b) => b.from >= 30).map((b) => b.correct);
  say($('sweepNote'), () => {
    let note = near.length && far.length
      ? T`The models read ${span(near)} of benchmark faces as labelled up to 30° of turn and ${span(far)} beyond. Those are different people at each angle, so they say how reliable the models are there, not how one face changes as it turns. `
      : '';
    const t = extras.turn;
    if (t) {
      const at = (deg) => t.rows.find((r) => r.turn === deg), within = (deg) => Math.round((at(deg).high - at(deg).low) / 2);
      note += T`On ${t.photos} photos taken at set angles, the tracker found ${[45, 60, 75, 90].map((d) => T`${pct(at(d).found)} of faces at ${d}°`).join(T(', '))}, so a full profile is often out of reach. ` +
        T`The angle is read from the tracked face: within about ${within(30)}° up to 30°, and only within about ${within(60)}° at 60°.`;
    }
    return note;
  });
  const R = extras.rating;
  if (R) {
    $('ratingBlock').hidden = false;
    ratingRows = createRankRows($('ratingRows'), [{ key: 'rating', name: N('Feminine to masculine'), detail: N('predicted rating, 0 to 100'), low: '0 · ' + R.low, high: '100 · ' + R.high }], { rating: R }, { format: fmtRating });
    say($('ratingLede'), () => T`In one study, people rated ${R.faces.toLocaleString('en')} computer-generated faces from 0 (${T(R.low)}) to 100 (${T(R.high)}). A linear readout of the image-text model's embedding, fitted to those ratings, predicts the rating of faces it has not seen with a correlation of ${R.r.toFixed(2)}, off by about ${Math.round(R.rmse)} points. The ratings fall in two clusters, which flatters that figure: among faces rated below 50 the correlation is ${R.within.below50.r.toFixed(2)}, among those above 50 it is ${R.within.above50.r.toFixed(2)}. This is the only number on the page fitted to graded ratings rather than to a choice between two labels.`);
    say($('ratingNote'), () => T('Limits: the rated faces are synthetic and tightly cropped, the raters were recruited online for one study, and the readout has not been checked against people rating webcam frames. ') +
      T`On the benchmark photos it separates women from men with AUC ${R.auc.toFixed(2)}. Ratings: ${R.source}, ${R.licence}; the fitted weights carry the same licence.`);
  }
  $('measuresBlock').hidden = false;
  $('othersLabel').hidden = false;
  const M = extras.measures;
  measureRows = createRankRows($('measureRows'), MEASURES.map((m) => ({ key: m.id, group: m.group, name: m.name, detail: m.detail, low: m.low || N('smaller'), high: m.high || N('larger') })), M.items, {
    format: fmtMeasure,
    pull: (key) => (analysis && analysis.extra && analysis.extra.measures ? measuresModel(analysis.extra.measures).pulls[key] : 0),
  });
  say($('measuresNote'), () => T`Pull is each measurement's share of a linear model fitted to all ${M.model.ids.length} at once (AUC ${M.model.auc.toFixed(2)} on benchmark faces it was not fitted to; the image models reach ${cfg.ensemble.auc.toFixed(3)} on the whole benchmark). ` +
    T('Measurements overlap, so single pulls are unstable and a small one can point the other way from its own row; read the larger ones. Landmarks come from a general face mesh that smooths individual shape, and depth is estimated from one picture: brow-ridge, nose and chin projection, which the literature rates among the strongest differences, cannot be measured this way. Tones move with lighting and makeup.'));
  $('conceptsBlock').hidden = false;
  const byConcept = Object.fromEntries(extras.concepts.items.map((c) => [c.id, c]));
  // how far a concept's score can be trusted to mean its name: best agreement with hand labels
  // (the weaker of women and men, where both could be checked)
  const agrees = (c) => { const a = c.check ? ['women', 'men', 'all'].filter((g) => c.check[g]).map((g) => c.check[g].auc) : []; return a.length ? Math.min(...a) : null; };
  const tagOf = (c) => { const a = agrees(c); return a == null ? N('unchecked') : a < 0.7 ? N('weak match') : ''; };
  conceptRows = createRankRows($('conceptRows'), extras.concepts.items.map((c) => ({ key: c.id, group: c.group, name: c.name, low: c.low, high: c.high, tag: tagOf(c) })), byConcept, {
    format: fmtConcept,
    extra: (key) => {
      const k = byConcept[key].check;
      if (!k) return [{ dim: T('Not checked against labelled photos') }];
      const parts = [N('women'), N('men'), 'all'].filter((g) => k[g]).map((g) => `${g === 'all' ? '' : T(g) + ' '}${k[g].auc.toFixed(2)}`);
      return parts.length ? [{ label: T`Matches label "${k.label}", AUC`, value: parts.join(' · ') }] : [{ dim: T('Too few labelled photos to check') }];
    },
  });
  const checked = extras.concepts.items.filter((c) => agrees(c) != null), weak = checked.filter((c) => agrees(c) < 0.7), dropped = extras.concepts.dropped || [];
  say($('conceptsNote'), () => {
    const names = dropped.map((d) => T`"${T(d.name)}"`).join(T(' and '));
    return T('Scores are the difference in similarity to the two descriptions, times 100. ') +
      (checked.length ? T`${checked.length} of the ${extras.concepts.items.length} concepts could be checked against hand-labelled photos, separately among women and among men, on photos that played no part in choosing the wording; the tooltip gives the agreement (AUC 0.5 is chance, 1 is perfect). ` +
        (weak.length ? T`${weak.length} agree poorly and are marked "weak match"; the rest have no labels to check against and are marked "unchecked". ` : T('The rest have no labels to check against and are marked "unchecked". ')) : '') +
      (dropped.length ? (dropped.length > 1 ? T`${names} were left out because the score went against the labels. ` : T`${names} was left out because the score went against the labels. `) : '') +
      T('A concept that is unchecked or a weak match shows what the model associates with the words, which may be something else that tends to come with them.');
  });
  $('glanceBlock').hidden = false;
  glanceChart = createGlanceChart($('glanceChart'), extras.glance, GLANCE_METRES);
  const g = extras.glance, small = String(g.sizes[g.sizes.length - 1]);
  say($('glanceNote'), () => T`Distances assume sharp eyesight (one arc minute) and a face 14 cm wide; they are a rough guide. Even at ${small} pixels the models still read ${pct(g.bySize[small].correct)} of benchmark faces as labelled (${pct(g.bySize.full.correct)} as recorded): with the face reduced to a smudge they go by hair, outline and clothing, as a person at that distance would. Blur is not the same as distance; gait, height and voice are not in the picture.`);
}

// Where benchmark women and men land at each glance size, for the tab on show: { size: { female, male, auc, correct } }, or null.
function glanceRefs() {
  if (view === 'combined') return extras.glance.bySize;
  const r = cfg.readReference && cfg.readReference.glance && cfg.readReference.glance[view];
  return r ? r.bySize : null;
}
// The glance chart for the tab on show: this frame's line, and that tab's benchmark bands where it has them.
function drawGlance(a) {
  if (!glanceChart) return;
  const refs = glanceRefs();
  glanceChart.update(a && a.base ? Object.fromEntries([['full', baseReads(a)[view]], ...Object.entries(a.glance).map(([px, r]) => [px, r[view]])]) : {}, refs, tabName());
  for (const k of document.querySelectorAll('.glance-band')) k.hidden = !refs;
  $('glanceNoBands').hidden = !!refs;
}
function renderExtras(a) {
  if (!extras) return;
  const x = a.extra || {}, A = pinned && pinned.of !== a ? pinned.snap : null;
  if (ratingRows) ratingRows.update({ rating: x.rating }, A && { rating: A.rating });
  measureRows.update(x.measures || {}, A && A.measures);
  conceptRows.update(x.concepts || {}, A && A.concepts);
  for (const k of document.querySelectorAll('.key-a')) k.hidden = !A;
  if (x.measures) {
    const m = measuresModel(x.measures), ref = extras.measures.model;
    rich($('measuresLede'), T`All measurements together: ${hi(asRead(m.logOdds))}, above ${hi(pct(shareBelow(ref.female, m.logOdds)))} of benchmark women and ${hi(pct(shareBelow(ref.male, m.logOdds)))} of men.`);
  } else $('measuresLede').textContent = '';
  drawGlance(a);
  renderCompare(a);
}

// Everything about one explained frame that the comparison needs.
// The stacked read of the explained frame; null unless all three models were in it.
function frameStacked(a) {
  if (!cfg.stack || !a.base) return null;
  const e = a.base[cfg.stack.embedding];
  return stackedScore(cfg.stack, Object.fromEntries(a.ids.map((id) => [id, a.base[id].margin])), e && e.embedding);
}
function snapshot(a) {
  const x = a.extra || {};
  return {
    score: combine(Object.fromEntries(a.ids.map((id) => [id, readScore(byId[id], a.base[id].margin)])), a.ids),
    stacked: frameStacked(a),
    rating: x.rating, measures: x.measures || {}, concepts: x.concepts || {},
    views: Object.fromEntries(VIEWS.map((v) => { const r = viewRead(v.id, 'combined'); return [v.id, r && !r.weak ? r.value : null]; })),
  };
}
async function keepAsA() {
  const a = analysis;
  if (!a || !a.complete) return;
  if (pinned) pinned.shot.bitmap.close();
  pinned = { of: a, snap: snapshot(a), shot: { ...a.shot, bitmap: await createImageBitmap(a.shot.bitmap), tag: 'A' } };
  $('btnKeepA').disabled = true;
  $('btnDropA').hidden = false;
  renderExtras(a);
}
function dropA() {
  if (pinned) pinned.shot.bitmap.close();
  pinned = null;
  $('btnDropA').hidden = true;
  $('btnKeepA').disabled = !(analysis && analysis.complete);
  if (analysis) { showFrozen([analysis.shot]); renderExtras(analysis); }
}

function renderCompare(a) {
  const block = $('compareBlock');
  block.hidden = !pinned;
  if (!pinned) return;
  const wrap = $('compareTable');
  if (pinned.of === a || !a.complete) {
    wrap.replaceChildren();
    $('compareMore').hidden = true;
    rich($('compareLede'), pinned.of === a ? T('Kept as frame A. Change one thing and explain another frame to compare.') : T('Measuring the new frame…'));
    return;
  }
  const A = pinned.snap, B = snapshot(a), rows = [];
  const add = (section, name, va, vb, noise, womenHigher, format, change = format) => {
    if (va == null || vb == null) return;
    const d = vb - va, beyond = noise != null && Math.abs(d) > noise;
    rows.push({ section, name, a: format(va), b: format(vb), change: change(d), noise: noise == null ? '·' : '±' + change(noise).replace(/^[+−]/, ''), beyond,
      verdict: noise == null ? T('no noise estimate') : beyond ? ((d > 0) === womenHigher ? T('beyond noise, towards where benchmark women sit') : T('beyond noise, towards where benchmark men sit')) : T('within noise') });
  };
  const p90 = (ref) => (ref && ref.retest ? ref.retest[1] : null);
  add(T('Whole frame'), T('Averaged score'), A.score, B.score, p90(extras.frame), true, (v) => signed(v));
  if (cfg.stack) add(T('Whole frame'), T('Stacked read'), A.stacked, B.stacked, cfg.stack.noise.take[1], true, (v) => signed(v));
  if (extras.rating) add(T('Whole frame'), T('Human-rated scale, 0 feminine to 100 masculine'), A.rating, B.rating, p90(extras.rating), false, fmtRating, (v) => signed(v, 0));
  for (const v of VIEWS) add(T('Each part on its own'), T(v.name), A.views[v.id], B.views[v.id], p90(extras.views[v.id]), true, asRead, (d) => T`${signed(d, 2)} log-odds`);
  for (const m of MEASURES) add(T('Named measurements'), T(m.name), A.measures[m.id], B.measures[m.id], p90(extras.measures.items[m.id]), extras.measures.items[m.id].womenHigher, fmtMeasure, (d) => signed(d, Math.abs(d) >= 10 ? 1 : Math.abs(d) >= 1 ? 2 : 3));
  for (const c of extras.concepts.items) add(T('Named concepts'), T(c.name), A.concepts[c.id], B.concepts[c.id], p90(c), c.womenHigher, fmtConcept);
  const all = $('compareAll').checked, beyond = rows.filter((r) => r.beyond).length;
  const table = el('table', { class: 'cmp' });
  const head = el('tr', {}, el('thead', {}, table));
  for (const h of ['', T('Frame A'), T('This frame'), T('Change'), T('Nine in ten re-captures stay within'), '']) el('th', { scope: 'col', text: h }, head);
  const body = el('tbody', {}, table);
  let section = null;
  for (const r of rows) {
    if (!all && !r.beyond) continue;
    if (r.section !== section) { section = r.section; el('td', { colspan: '6', text: section }, el('tr', { class: 'sep' }, body)); }
    const tr = el('tr', { class: r.beyond ? 'beyond' : '' }, body);
    for (const t of [r.name, r.a, r.b, r.change, r.noise]) el('td', { text: t }, tr);
    const flag = el('td', { class: 'flag' }, tr);
    el('i', {}, flag);
    flag.append(r.verdict);
  }
  wrap.replaceChildren(table);
  if (!all && !beyond) wrap.replaceChildren(el('p', { class: 'note', text: T('No row moved more than re-captures of the same face usually do.') }));
  rich($('compareLede'), T`${hi(T`${beyond} of ${rows.length} rows`)} moved more than re-capture noise; about ${Math.round(rows.length / 10)} would by chance.`);
  $('compareMore').hidden = false;
  $('compareNote').textContent = T`A row counts as moved when it changed more than nine in ten re-captures of the same face do. With ${rows.length} rows, about ${Math.round(rows.length / 10)} cross that line by chance, so look for rows that tell one story rather than at any single one. ` +
    T`The noise level for each row is the change between two simulated captures of the same benchmark photo (${extras.pairs.retest} pairs: small shifts in tilt, crop, light and sharpness). ` +
    T('Real retakes may differ more, and a head turn moves the parts more than that, so keep the angle the same between the two frames. Good things to change: the light, hair, makeup, expression.');
}

function exportExtras(a) {
  if (!extras) return {};
  const x = a.extra || {}, rank = (ref, v) => (v == null ? null : { value: v, aboveShareOfWomen: shareBelow(ref.female, v), aboveShareOfMen: shareBelow(ref.male, v), auc: ref.auc });
  const model = x.measures ? measuresModel(x.measures) : null;
  return {
    humanRatedScale: extras.rating ? { scale: '0 = feminine, 100 = masculine', ...rank(extras.rating, x.rating) } : null,
    measurements: x.measures ? Object.fromEntries(MEASURES.map((m) => [m.id, { ...rank(extras.measures.items[m.id], x.measures[m.id]), pullLogOdds: model.pulls[m.id] }])) : null,
    measurementsModel: model ? { logOdds: model.logOdds, pFemale: 1 / (1 + Math.exp(-model.logOdds)), auc: extras.measures.model.auc } : null,
    concepts: x.concepts ? Object.fromEntries(extras.concepts.items.map((c) => [c.id, rank(c, x.concepts[c.id])])) : null,
    glance: Object.fromEntries(Object.entries(a.glance).map(([px, r]) => [px, { score: r.combined, stacked: r.stacked, models: Object.fromEntries(a.ids.map((id) => [id, r[id]])), metres: Math.round(GLANCE_METRES / px) }])),
    headPose: a.shot && a.shot.points3 ? headPose(a.shot.points3) : null,
    featureToggles: toggles.of === a ? toggles.result : null,
    measurementWarps: exportWarps(a),
  };
}

// Head-turn sweep. Frames are captured at the tracker's rate, a few at each angle, and scored
// afterwards from a queue, so how fast the head turns does not decide how much of the chart
// fills in. A captured frame is kept as the aligned picture the engine would have made of it.
// turn < 0: towards the left of the mirrored preview.
const SWEEP_GAP = 120, SWEEP_IDLE = 8000, SWEEP_LIMIT = 90000, SWEEP_THUMB = 168;
let sweepStage = null;
const combinedOf = (margins) => { const ids = Object.keys(margins); return ids.length ? ids.reduce((t, id) => t + readScore(byId[id], margins[id]), 0) / ids.length : null; };
function alignedStage(image, lmk) {
  const st = cfg.stage, M = stageMatrix(lmk, st);
  if (!sweepStage) sweepStage = Object.assign(document.createElement('canvas'), { width: st.size, height: st.size });
  const c = sweepStage.getContext('2d', { willReadFrequently: true });
  c.imageSmoothingEnabled = true;
  c.imageSmoothingQuality = 'high';
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.fillStyle = '#000';
  c.fillRect(0, 0, st.size, st.size);
  c.setTransform(M[0], M[1], M[2], M[3], M[4], M[5]);
  c.drawImage(image, 0, 0);
  c.setTransform(1, 0, 0, 1, 0, 0);
  return { canvas: sweepStage, M };
}
function sweepSee(video, lmk, pts3, now) {
  const turn = -headPose(pts3).yaw;
  sweep.now = turn;
  if (sweepChart) sweepChart.point(turn);
  if (!sweep.on) return;
  const bin = sweepBinOf(turn), inBin = sweep.samples.filter((x) => x.bin === bin);
  if (inBin.length >= SWEEP_KEEP || (inBin.length && now - inBin[inBin.length - 1].at < SWEEP_GAP)) return;
  const { canvas, M } = alignedStage(video, lmk), run = sweep.run;
  // what the widest model crop covers, mirrored like the preview
  const thumb = Object.assign(document.createElement('canvas'), { width: SWEEP_THUMB, height: SWEEP_THUMB }), t = thumb.getContext('2d');
  const side = cfg.stage.frame * 1.4, off = (cfg.stage.size - side) / 2;
  t.translate(SWEEP_THUMB, 0);
  t.scale(-1, 1);
  t.drawImage(canvas, off, off, side, side, 0, 0, SWEEP_THUMB, SWEEP_THUMB);
  const sample = { turn, bin, at: now, M, landmarks: lmk.slice(), thumb, stage: null, score: null };
  // the canvas is copied now; the promise only hands the copy over
  createImageBitmap(canvas).then((b) => { if (run === sweep.run) { sample.stage = b; sweepPump(); } else b.close(); }).catch((err) => { console.warn(err); sample.failed = true; });
  sweep.samples.push(sample);
  sweep.lastKept = now;
  sweepRefresh();
}
function sweepMiss() {
  if (sweep.now == null) return;
  if (sweep.on) { sweep.lost.push(sweep.now); sweepStatus(); }
  sweep.now = null;
  if (sweepChart) sweepChart.point(null);
}
// The captured frame to score next: from the angle with the fewest scored frames, so the
// whole range gets a first reading before any angle gets its second.
function sweepNext() {
  const scored = {};
  for (const x of sweep.samples) if (x.score != null) scored[x.bin] = (scored[x.bin] || 0) + 1;
  let best = null, least = Infinity;
  for (const x of sweep.samples) {
    if (x.score != null || !x.stage || x.failed) continue;
    const n = scored[x.bin] || 0;
    if (n < least) { best = x; least = n; }
  }
  return best;
}
// With the camera on, the engine is shared with the live reading: three runs in four go to
// the captured frames while any are waiting.
function sweepTurn() {
  return sweep.turns++ % 4 !== 3 ? sweepNext() : null;
}
function sweepScore(x) {
  scoring = true;
  const bitmap = x.stage, run = sweep.run;
  x.stage = null;
  engine.call('score', { image: bitmap, landmarks: x.landmarks, Mstage: x.M, ids: [...loaded] }, null, [bitmap])
    .then((r) => { x.score = combinedOf(r.margins); x.margins = r.margins; if (x.score == null) x.failed = true; })
    .catch((err) => { console.warn(err); x.failed = true; })
    .finally(() => { x.landmarks = null; scoring = false; if (run === sweep.run) sweepRefresh(); sweepPump(); });
}
// Without the camera's own loop running, the queue drives itself.
function sweepPump() {
  if (scoring || heavy || (source === 'camera' && stream)) return;
  const x = sweepNext();
  if (x) sweepScore(x);
}
function sweepClear() {
  sweep.run++;
  for (const x of sweep.samples) if (x.stage) x.stage.close();
  sweep.samples = [];
  sweep.lost = [];
  sweep.ended = null;
}
function sweepRefresh() {
  sweepChart.update(sweep.samples);
  $('btnSweepClear').hidden = sweep.on || !sweep.samples.length;
  sweepStatus();
}
function toggleSweep(why = null) {
  sweep.on = !sweep.on && source === 'camera';
  if (sweep.on) { sweepClear(); sweep.started = sweep.lastKept = performance.now(); sweep.turns = 0; }
  else sweep.ended = why;
  say($('btnSweep'), () => (sweep.on ? T('Stop sweep') : T('Start sweep')));
  $('btnSweep').classList.toggle('recording', sweep.on);
  sweepRefresh();
  sweepPump();
}
function sweepStatus() {
  const all = sweep.samples, n = all.length, done = all.filter((x) => x.score != null || x.failed).length;
  const side = (t) => (Math.abs(t) < 5 ? T('facing the camera') : t < 0 ? T`${Math.abs(Math.round(t))}° left` : T`${Math.abs(Math.round(t))}° right`);
  const bins = sweepBins(all);
  let text;
  if (sweep.on) {
    const lost = sweep.now == null && sweep.lost.length ? sweep.lost[sweep.lost.length - 1] : null;
    text = !n ? T('Recording. Turn your head to one side as far as it goes, then to the other.')
      : T`Recording: ${hi(T`${bins.length} of ${SWEEP_BINS} angles`)}, ${hi(T`${done} of ${n}`)} frames scored. ` +
        (lost != null ? T`Tracker lost the face at about ${hi(side(lost))}; turn back.`
          // the pause only ends a sweep that has a dozen frames (see the timer above): say what will happen
          : n < 12 ? T`Keep turning. It stops by itself once it has run for ${Math.round(SWEEP_LIMIT / 1000)} seconds.`
            : T`Stops by itself ${Math.round(SWEEP_IDLE / 1000)} seconds after the last new frame.`);
  } else if (!n) text = source === 'camera' ? T('Ready. Start a sweep, then turn your head to one side as far as it goes, and then to the other.') : T('Start the camera to run a sweep.');
  else {
    const turns = all.map((x) => x.turn), ends = [side(Math.min(...turns)), side(Math.max(...turns))];
    const reach = ends[0] === ends[1] ? T`all at ${hi(ends[0])}` : T`from ${hi(ends[0])} to ${hi(ends[1])}`;
    const ended = sweep.ended ? T` Stopped because ${sweep.ended()}.` : '';
    if (done < n) text = T`Scoring the captured frames: ${hi(T`${done} of ${n}`)}.` + ended;
    else {
      const read = bins.filter((b) => b.n);
      // the furthest turn on each side at which the tracker let go
      const lostFar = [Math.min(0, ...sweep.lost), Math.max(0, ...sweep.lost)].filter((t) => Math.abs(t) > 35);
      const tracker = lostFar.length ? '\n' + T`Tracker lost the face at about ${lostFar.map((t) => hi(side(t))).join(T(' and '))}: nothing to score beyond that.` : '';
      if (read.length < 3) text = T`${n} frames ${reach}: too few angles to compare. Run it again and turn further.` + ended + tracker;
      else {
        const low = read.reduce((x, b) => (b.median < x.median ? b : x)), high = read.reduce((x, b) => (b.median > x.median ? b : x));
        const front = read.reduce((x, b) => (Math.abs(b.turn) < Math.abs(x.turn) ? b : x));
        const repeats = read.filter((b) => b.n > 1).map((b) => b.high - b.low).sort((p, q) => p - q);
        const where = (b) => (b.k === 0 ? T('facing the camera') : T`at ${side(b.turn)}`);
        text = T`${hi(T`${n} frames at ${read.length} angles`)}, ${reach}.` + ended + '\n' +
          (front.k === 0 ? T`Facing the camera: ${hi(signed(front.median))}. ` : T`Closest to facing the camera (${side(front.turn)}): ${hi(signed(front.median))}. `) +
          T`Lowest: ${hi(signed(low.median))}, ${hi(where(low))}. Highest: ${hi(signed(high.median))}, ${hi(where(high))}. Spread across angles: ${hi(T`${Math.round(high.median - low.median)} points`)}.` + '\n' +
          (repeats.length ? T`Frames at the same angle differ by about ${hi(T`${Math.round(repeats[repeats.length >> 1])} points`)}; a spread near that size is noise.` : T('No angle has two frames, so there is no measure of noise: turn a little more slowly.')) + tracker;
      }
    }
  }
  rich($('sweepStatus'), text);
}

// ---- switch features on and off -----------------------------------------------------------
// Any set of regions hidden at once, scored on demand. The selection is kept from one frame to
// the next, so the same combination can be read on several frames.
const toggles = { hidden: new Set(), seq: 0, timer: 0, of: null, result: null };
function buildToggleUI() {
  const host = $('toggleChips');
  for (const [group, title] of [['face', N('The face')], ['context', N('Around the face')]]) {
    el('div', { class: 'group-label', text: () => T(title) }, host);
    const row = el('div', { class: 'chips' }, host);
    REGIONS.forEach((r, i) => {
      if (r.group !== group) return;
      const b = el('button', { type: 'button', class: 'chip', 'aria-pressed': 'true', 'data-region': String(i), text: () => T(r.name), disabled: '' }, row);
      b.addEventListener('click', () => { if (toggles.hidden.has(i)) toggles.hidden.delete(i); else toggles.hidden.add(i); toggleChanged(); });
    });
  }
  for (const b of document.querySelectorAll('#toggleBlock [data-preset]')) {
    b.disabled = true;
    b.addEventListener('click', () => {
      const all = REGIONS.map((_, i) => i), kind = b.dataset.preset;
      const hide = kind === 'all' ? [] : kind === 'face' ? CONTEXT_LABELS : kind === 'context' ? FACE_LABELS : all.filter((i) => !toggles.hidden.has(i));
      toggles.hidden = new Set(hide);
      toggleChanged();
    });
  }
  $('toggleFill').addEventListener('change', toggleChanged);
}
function toggleChanged() {
  for (const b of document.querySelectorAll('#toggleChips .chip')) b.setAttribute('aria-pressed', String(!toggles.hidden.has(Number(b.dataset.region))));
  clearTimeout(toggles.timer);
  toggles.timer = setTimeout(runToggle, 120);
}
// Enable the controls once a frame is explained; score the kept selection on each new frame.
function syncToggles(a) {
  for (const b of document.querySelectorAll('#toggleChips .chip, #toggleBlock [data-preset]')) b.disabled = !a.complete;
  if (toggles.of === a) return;
  if (a.complete) { toggles.of = a; toggles.result = toggles.reads = null; runToggle(); }
  else { say($('toggleCaption'), () => T('Measuring the new frame…')); $('toggleResult').classList.add('busy'); }
}
async function runToggle() {
  const a = analysis;
  if (!a || !a.complete) return;
  const mine = ++toggles.seq, hide = [...toggles.hidden].sort((x, y) => x - y), fill = $('toggleFill').value;
  $('toggleResult').classList.add('busy');
  let r;
  try { r = await engine.call('custom', { hide, fill }); } catch (err) { console.warn(err); return; }
  if (mine !== toggles.seq || analysis !== a) { r.picture.close(); return; }
  const c = $('toggleCanvas');
  c.getContext('2d').drawImage(r.picture, 0, 0, c.width, c.height);
  r.picture.close();
  const now = readsOf(a, r.margins, r.embedding), full = baseReads(a);
  toggles.result = { hidden: hide.map((i) => REGIONS[i].id), fill, score: now.combined, wholeFrame: full.combined, stacked: now.stacked, wholeFrameStacked: full.stacked, margins: r.margins, models: Object.fromEntries(a.ids.map((id) => [id, now[id]])) };
  toggles.reads = { of: a, now, full, kept: REGIONS.map((_, i) => i).filter((i) => !toggles.hidden.has(i)).join() };
  drawToggle();
  $('toggleResult').classList.remove('busy');
}
// The even point of the tab on show: where a benchmark face is as likely to carry either label.
const evenOfTab = () => (view === 'combined' ? cfg.ensemble.even ?? 0 : view === 'stacked' ? cfg.stack.even ?? 0 : evenOf(byId[view]));
// The result of the last selection, for the tab on show.
function drawToggle() {
  const t = toggles.reads, res = toggles.result;
  if (!t || !res || t.of !== analysis) return;
  const now = t.now[view], full = t.full[view], hidden = res.hidden.length, shown = REGIONS.length - hidden;
  $('toggleCaption').textContent = !hidden ? T('Everything shown: the whole frame.') : !shown ? T('Everything covered: a blank picture.')
    : T`${shown} of ${REGIONS.length} parts shown.`;
  const [dotA, dot] = $('toggleTrack').querySelectorAll('.dot');
  dotA.hidden = dot.hidden = now == null;
  if (now == null) $('toggleScore').replaceChildren(document.createTextNode('·'), el('small', { text: T`No ${tabName()} read: not all models are loaded` }));
  else {
    const word = { female: T('reads female'), male: T('reads male'), '': T('on the line') }[sideOf(now, evenOfTab())];
    $('toggleScore').replaceChildren(document.createTextNode(signed(now)), el('small', { text: `${word} · ${hidden ? T`${signed(now - full)} from the whole frame (${signed(full)})` : T('the whole frame')}` }));
    const at = (v) => Math.min(100, Math.max(0, ((v + 200) / 400) * 100)) + '%';
    dotA.style.left = at(full);
    dot.style.left = at(now);
  }
  $('toggleEyebrow').textContent = T`${tabName()} score with this selection`;
  let detail = VIEW_TABS().filter((id) => id !== view && t.now[id] != null).map((id) => `${tabLabel(id)} ${hi(signed(t.now[id]))}`).join(' · ') + T('.');
  // the same set as one of the calibrated views: that view's rank applies
  const match = res.fill === 'flat' && VIEWS.find((v) => !v.gray && !v.soften && [...v.keep].sort((x, y) => x - y).join() === t.kept);
  if (match) {
    const v = shownViewRead(match.id);
    if (v && v.value != null && !v.weak) detail += T` Same as "${T(match.name)}" above: ${hi(asRead(v.value))} once calibrated, above ${hi(pct(shareBelow(v.ref.female, v.value)))} of benchmark women and ${hi(pct(shareBelow(v.ref.male, v.value)))} of men.`;
  }
  rich($('toggleDetail'), detail);
}

// ---- one measurement changed ----------------------------------------------------------------
// The explained frame, warped so that one facial measurement takes another value (warp.js),
// and read by the models again. Above: one measurement at a time, to any value the warp
// reaches. Below: every measurement one step down and one step up, worked out in the
// background (aheadRun). Both need the frame's landmarks and the benchmark figures of extras.json.
const warp = { measure: null, of: null, reach: null, target: null, result: null, picture: null, seq: 0, timer: 0, peek: false };
let warpStrip = null, warpRows = null;
const isTone = (id) => TONABLE.includes(id);
const warpList = () => MEASURES.filter((m) => (WARPABLE.includes(m.id) || isTone(m.id)) && extras.measures.items[m.id]);
const warpSd = (id) => extras.measures.model.sd[extras.measures.model.ids.indexOf(id)];
const canWarp = (a) => !!(extras && extras.measures && a && a.shot && a.shot.points3 && a.extra && a.extra.measures);
// What the table asks for: each measurement a step below and a step above its value on this frame.
// (A tone that could not be read on this frame, its part being out of the picture, is left out.)
const warpItems = (a) => warpList().filter((m) => a.extra.measures[m.id] != null).flatMap((m) => [-1, 1].map((sign) => ({ measure: m.id, end: sign < 0 ? 'low' : 'high', target: a.extra.measures[m.id] + sign * WARP_STEP * warpSd(m.id) })));
// One warped picture as the page keeps it: the value asked for and reached, every tab's read, and the other measurements as they then are.
const warpEntry = (a, r, asked) => ({ asked, value: r.value, from: r.from, range: r.range, margins: r.margins, reads: readsOf(a, r.margins, r.embedding), measures: r.measures });
// How far a warp got, in steps of the benchmark's standard deviation.
const warpSteps = (id, e) => (e.value - e.from) / warpSd(id);

function buildWarpUI() {
  if (!extras || !extras.measures) return;
  const list = warpList(), select = $('warpMeasure');
  let group = null, set = null;
  for (const m of list) {
    if (m.group !== group) { group = m.group; set = el('optgroup', { label: () => T(m.group) }, select); }
    el('option', { value: m.id, text: () => T(m.name) }, set);
  }
  select.addEventListener('change', () => pickWarp(select.value));
  $('warpSlider').addEventListener('input', () => { warp.target = warpValueAt($('warpSlider').value / 1000); warpChanged(); });
  // The slider has a thousand positions for the mouse. An arrow key would move it by one of them,
  // which shows nothing, so the keys take larger steps: a hundredth of the scale, a twentieth by page.
  $('warpSlider').addEventListener('keydown', (e) => {
    const by = { ArrowLeft: -10, ArrowDown: -10, ArrowRight: 10, ArrowUp: 10, PageDown: -50, PageUp: 50 }[e.key];
    if (!by || e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return; // with Shift: the browser's own single step
    e.preventDefault();
    const slider = $('warpSlider'), to = Math.max(Number(slider.min), Math.min(Number(slider.max), Number(slider.value) + by));
    if (to === Number(slider.value)) return;
    slider.value = String(to);
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  for (const b of document.querySelectorAll('#warpBlock [data-warp]')) {
    b.addEventListener('click', () => {
      const kind = b.dataset.warp;
      warp.target = kind === 'reset' ? null : extras.measures.items[warp.measure][kind][50];
      warpChanged();
    });
  }
  $('warpPeek').addEventListener('click', () => { warp.peek = !warp.peek; drawWarp(); });
  warpRows = createWarpRows($('warpRows'), list.map((m) => ({ key: m.id, group: m.group, name: m.name, low: m.low, high: m.high })), {
    onPick: (key) => { pickWarp(key); $('warpBlock').scrollIntoView({ block: 'nearest', behavior: 'smooth' }); },
    describe: warpTip,
  });
  say($('warpNote'), () => {
    const study = extras.warps, nameOf = (id) => T(MEASURES.find((m) => m.id === id).name), share = (v) => (v < 0.05 ? T('none') : pct(v));
    const seen = study ? Object.entries(study.items).filter(([, x]) => x.seen != null).map(([id, x]) => [id, x.seen]).sort((x, y) => x[1] - y[1]) : [];
    return T`The table moves each measurement one step down and one step up: a step is ${WARP_STEP === 1 ? T('one standard deviation') : T`${WARP_STEP} standard deviations`} among benchmark faces, or as far as the change goes. ` +
      (study ? T`Each tick is the average change over ${study.faces} benchmark faces given the same step. ` : '') +
      T('A warp only moves pixels: it changes outlines and spacing, not what skin or hair looks like, and it cannot turn the head. The models also react to the warp itself, so on one frame a few points either way are noise. Trust a measurement more when its two directions move the read opposite ways and the frame agrees with the ticks. ') +
      T('A tone is moved by shading the part it is read from, with a soft edge that leaves eyeballs and teeth alone: darker all over, but lighter or less red only as far as the skin beside it, so some values are out of reach. Its value is read back from the shaded picture. ') +
      T('Shape values are those of the landmarks that steer the warp. ') +
      (seen.length ? T`Given the warped picture, the landmark tracker itself sees less: ${share((seen[Math.floor((seen.length - 1) / 2)][1] + seen[Math.floor(seen.length / 2)][1]) / 2)} of the change for the median measurement, from ${share(seen[0][1])} for ${nameOf(seen[0][0])} to ${share(seen[seen.length - 1][1])} for ${nameOf(seen[seen.length - 1][0])}. ` : '') +
      T('Neighbouring measurements move with the one chosen; the line under the score lists them.');
  });
  $('warpMarkNote').hidden = !extras.warps;
  if (extras.warps) say($('warpMarkText'), () => T`average of ${extras.warps.faces} benchmark faces`);
  $('warpBlock').hidden = false;
  pickWarp(list[0].id);
}
// The measurement the control works on. Each has its own axis, turned so that benchmark women's side is on the right.
function pickWarp(id) {
  const m = MEASURES.find((x) => x.id === id), ref = extras.measures.items[id];
  warp.measure = id;
  warp.target = null;
  warp.reach = null;
  $('warpMeasure').value = id;
  warpStrip = createStrip($('warpStrip'), ref, { labels: false, compact: true, domain: [ref.lo, ref.hi], flip: !ref.womenHigher, ticks: [ref.female[50], ref.male[50]], bins: 36, smooth: 3, title: (v) => `${T(m.name)} · ${fmtMeasure(v)}` });
  say($('warpLow'), () => T.of(id, ref.womenHigher ? m.low : m.high));
  say($('warpHigh'), () => T.of(id, ref.womenHigher ? m.high : m.low));
  if (warpRows) warpRows.highlight(id);
  warp.seq++; // whatever is on its way was for another measurement
  setWarpResult(null);
  fetchWarpReach();
  drawWarp();
}
// The slider runs along the strip above it: a share of its width, from the left, to a value and back.
function warpValueAt(share) {
  const ref = extras.measures.items[warp.measure];
  return ref.womenHigher ? ref.lo + share * (ref.hi - ref.lo) : ref.hi - share * (ref.hi - ref.lo);
}
function warpShareOf(value) {
  const ref = extras.measures.items[warp.measure], t = (value - ref.lo) / (ref.hi - ref.lo);
  return Math.min(1, Math.max(0, ref.womenHigher ? t : 1 - t));
}
function setWarpResult(result, picture = null) {
  if (warp.picture) warp.picture.close();
  warp.result = result;
  warp.picture = picture;
}
// How far this measurement can go on this frame: from the table if it has got there, else asked for (no model runs).
async function fetchWarpReach() {
  const a = analysis, id = warp.measure;
  if (!a || warp.of !== a || !canWarp(a) || a.extra.measures[id] == null) return;
  const known = a.warps[id] && (a.warps[id].low || a.warps[id].high);
  let r = known;
  if (!r) { try { r = await engine.call('warpReach', { measure: id }); } catch (err) { console.warn(err); return; } }
  if (analysis !== a || warp.of !== a || warp.measure !== id) return;
  warp.reach = { from: r.from, range: r.range };
  drawWarp();
}
function warpChanged() {
  warp.peek = false; // a new value is asked for: show what it does, not the original
  clearTimeout(warp.timer);
  warp.timer = setTimeout(runWarp, 120);
  drawWarp(); // the marker follows the slider at once; the read follows when it is in
}
function syncWarp(a) {
  if (!warpRows) return;
  if (warp.of === a) return;
  if (a.complete) {
    warp.of = a;
    warp.target = null;
    warp.reach = null;
    warp.peek = false;
    warp.seq++;
    setWarpResult(null);
    $('warpResult').classList.remove('busy'); // a read of the frame before, still on its way, is no longer waited for
    fetchWarpReach();
  }
  drawWarp();
  drawWarpRows();
}
async function runWarp() {
  const a = analysis, id = warp.measure;
  if (!a || !a.complete || warp.of !== a || !canWarp(a) || a.extra.measures[id] == null) return;
  const mine = ++warp.seq, target = warp.target;
  if (target == null) { setWarpResult(null); $('warpResult').classList.remove('busy'); drawWarp(); return; } // (a read still on its way is dropped when it lands)
  $('warpResult').classList.add('busy');
  let r;
  try { r = await engine.call('warp', { measure: id, target }); } catch (err) { console.warn(err); if (mine === warp.seq) $('warpResult').classList.remove('busy'); return; }
  if (mine !== warp.seq || analysis !== a) { r.picture.close(); if (mine === warp.seq) $('warpResult').classList.remove('busy'); return; }
  warp.reach = { from: r.from, range: r.range };
  const result = { of: a, measure: id, ...warpEntry(a, r, target), again: undefined };
  setWarpResult(result, r.picture);
  $('warpResult').classList.remove('busy');
  drawWarp();
  // What the tracker itself makes of the warped picture, against what it makes of the aligned
  // frame as it is (not of the camera frame: finding a face afresh moves the landmarks a little).
  // A tone is read from the changed picture itself, so there is nothing to compare.
  if (isTone(id)) return;
  try {
    a.stillMeasures ||= measureStill(a.stage);
    const [before, after] = [await a.stillMeasures, await measureStill(r.picture)];
    if (warp.result !== result) return;
    result.again = before && after ? { before: before[id], after: after[id] } : null;
    drawWarp();
  } catch (err) { console.warn(err); }
}
function drawWarp() {
  if (!warpRows) return;
  const a = analysis, id = warp.measure, m = MEASURES.find((x) => x.id === id), ref = extras.measures.items[id];
  const ready = !!a && warp.of === a && canWarp(a) && a.extra.measures[id] != null, res = ready && warp.result && warp.result.of === a && warp.result.measure === id ? warp.result : null;
  const c = $('warpCanvas'), ctx = c.getContext('2d'), slider = $('warpSlider');
  for (const b of document.querySelectorAll('#warpBlock [data-warp]')) b.disabled = !ready || !warp.reach;
  slider.disabled = !ready || !warp.reach;
  $('warpPeek').disabled = !res;
  if (!res) warp.peek = false;
  $('warpPeek').classList.toggle('on', warp.peek); // its label then offers the way back
  $('warpEyebrow').textContent = T`${tabName()} score with this change`;
  const [dotA, dot] = $('warpTrack').querySelectorAll('.dot');
  if (!ready) {
    warpStrip.set(null);
    warpStrip.setCompare(null);
    dotA.hidden = dot.hidden = true;
    $('warpScore').textContent = '·';
    $('warpDetail').textContent = '';
    say($('warpCaption'), () => (!a ? T('Explain a frame to start.') : !a.complete ? T('Measuring the new frame…') : !canWarp(a) ? T('No face landmarks for this frame, so nothing can be changed.') : T('This measurement could not be read on this frame.')));
    if (a && a.stage && a.complete) ctx.drawImage(a.stage, 0, 0, c.width, c.height); else ctx.clearRect(0, 0, c.width, c.height);
    return;
  }
  const from = a.extra.measures[id], value = res ? res.value : from, asked = warp.target;
  // the picture: the warped one, or the frame as it is (nothing changed yet, or "Show original")
  ctx.drawImage(res && !warp.peek ? warp.picture : a.stage, 0, 0, c.width, c.height);
  const word = (v) => T.of(id, v < from ? m.low : m.high);
  say($('warpCaption'), () => (warp.peek ? T('The frame as it is.') : !res || Math.abs(value - from) < 1e-9 ? T`${T(m.name)} ${fmtMeasure(from)}: nothing changed.` : T`${T(m.name)} ${fmtMeasure(from)} → ${fmtMeasure(value)} (${word(value)}).`));
  // the strip: this frame's value, the value now, and how far the warp can take it
  warpStrip.setCompare(from);
  // While a new value is on its way the marker and the slider show what was asked for, held
  // within the warp's reach; once it is in, what was reached.
  const pending = asked !== (res ? res.asked : null), reach = warp.reach;
  const within = (v) => (reach ? Math.min(reach.range[1], Math.max(reach.range[0], v)) : v), shown = within(pending ? asked ?? from : value);
  warpStrip.set(shown, reach ? reach.range[0] : shown, reach ? reach.range[1] : shown);
  slider.value = String(Math.round(1000 * warpShareOf(shown)));
  // the read
  const full = baseReads(a), now = res ? res.reads : full, n = now[view], f = full[view];
  dotA.hidden = dot.hidden = n == null;
  if (n == null) $('warpScore').replaceChildren(document.createTextNode('·'), el('small', { text: T`No ${tabName()} read: not all models are loaded` }));
  else {
    const side = { female: T('reads female'), male: T('reads male'), '': T('on the line') }[sideOf(n, evenOfTab())];
    $('warpScore').replaceChildren(document.createTextNode(signed(n)), el('small', { text: `${side} · ${res ? T`${signed(Math.round(n) - Math.round(f))} from the whole frame (${signed(f)})` : T('the whole frame')}` })); // the difference of the two figures as shown
    const at = (v) => Math.min(100, Math.max(0, ((v + 200) / 400) * 100)) + '%';
    dotA.style.left = at(f);
    dot.style.left = at(n);
  }
  let detail = VIEW_TABS().filter((t) => t !== view && now[t] != null).map((t) => `${tabLabel(t)} ${hi(signed(now[t]))}`).join(' · ') + T('.');
  if (res) {
    const short = Math.abs(res.value - res.asked) > 0.02 * warpSd(id);
    if (short) detail += T` Asked for ${fmtMeasure(res.asked)}, reached ${hi(fmtMeasure(res.value))}: as far as this change goes.`;
    // the tracker's own account of the warped picture, once the change is large enough to tell
    if (res.again && Math.abs(res.value - res.from) >= 0.3 * warpSd(id)) {
      const share = (res.again.after - res.again.before) / (res.value - res.from);
      detail += share < 0.05 ? T(' Measured again from the warped picture, the landmark tracker sees none of this change.') : T` Measured again from the warped picture, the landmark tracker sees ${hi(pct(Math.min(share, 9.99)))} of this change.`;
    }
    // what else moved: the other measurements, in steps of their own, largest first
    const others = warpList().filter((o) => o.id !== id && res.measures[o.id] != null && a.extra.measures[o.id] != null).map((o) => ({ o, d: (res.measures[o.id] - a.extra.measures[o.id]) / warpSd(o.id) }))
      .filter((x) => Math.abs(x.d) >= 0.25).sort((x, y) => Math.abs(y.d) - Math.abs(x.d)).slice(0, 4);
    if (others.length) detail += T` Also moved, in standard deviations: ${others.map((x) => `${T(x.o.name)} ${hi(signed(x.d, 1))}`).join(T(', '))}.`;
  } else if (reach && reach.range[1] - reach.range[0] < 0.1 * warpSd(id)) detail += T(' This measurement can hardly be moved on this frame.');
  rich($('warpDetail'), detail);
}
// The table: for the tab on show, how far the read moves with each measurement a step down and a step up.
function drawWarpRows() {
  if (!warpRows) return;
  const a = analysis, values = {};
  let most = 0;
  if (a && a.warps && a.base) {
    const full = baseReads(a);
    for (const [id, ends] of Object.entries(a.warps)) {
      values[id] = {};
      for (const end of ['low', 'high']) {
        if (!ends[end]) continue;
        values[id][end] = ends[end].reads[view] == null ? null : ends[end].reads[view] - full[view];
        for (const t of VIEW_TABS()) if (ends[end].reads[t] != null) most = Math.max(most, Math.abs(ends[end].reads[t] - full[t])); // one scale for every tab
      }
    }
  }
  // ticks: the average benchmark face, the same step each way (tools/study_warps.py)
  const study = extras.warps, marks = study ? Object.fromEntries(Object.entries(study.items).map(([id, x]) => [id, { low: x.low[view], high: x.high[view] }])) : null;
  if (marks) for (const x of Object.values(marks)) most = Math.max(most, Math.abs(x.low ?? 0), Math.abs(x.high ?? 0));
  warpRows.update(values, niceMax(most), marks);
  warpRows.highlight(warp.measure);
}
function warpTip(id) {
  const a = analysis, m = MEASURES.find((x) => x.id === id), ref = extras.measures.items[id], lines = [{ title: T(m.name) }, { dim: T.of(id, m.detail) }];
  const ends = a && a.warps && a.warps[id];
  if (!a || !canWarp(a)) lines.push({ dim: T('Explain a frame to measure this') });
  else {
    const full = baseReads(a)[view];
    lines.push({ label: T('This frame'), value: a.extra.measures[id] == null ? '·' : `${fmtMeasure(a.extra.measures[id])} · ${signed(full)}` });
    for (const end of ['low', 'high']) {
      const e = ends && ends[end], name = T.of(id, m[end]);
      if (!e) { lines.push({ label: name, value: '·' }); continue; }
      const got = Math.abs(warpSteps(id, e));
      lines.push({ label: got < 0.05 * WARP_STEP ? T`${name} (out of reach)` : got < 0.9 * WARP_STEP ? T`${name} (${got.toFixed(1)} of a step)` : name, value: e.reads[view] == null ? '·' : T`${fmtMeasure(e.value)} · ${signed(e.reads[view])} (${signed(Math.round(e.reads[view]) - Math.round(full))})` });
    }
    if (ends && ends.low && ends.high && ends.low.reads[view] != null) {
      const lo = ends.low.reads[view] - full, up = ends.high.reads[view] - full;
      if (lo * up > 0 && Math.min(Math.abs(lo), Math.abs(up)) >= 3) lines.push({ dim: isTone(id) ? T('Both directions move the read the same way: more likely the shading itself than the tone.') : T('Both directions move the read the same way: more likely the warp itself than the shape.') });
    }
  }
  const study = extras.warps && extras.warps.items[id];
  if (study && study.low[view] != null) {
    lines.push({ label: T`Average of ${extras.warps.faces} benchmark faces`, value: `${T.of(id, m.low)} ${signed(study.low[view])} · ${T.of(id, m.high)} ${signed(study.high[view])}` });
    if (study.seen != null) lines.push({ label: T('Of such a change, the landmark tracker sees'), value: study.seen < 0.05 ? T('none') : pct(study.seen) });
  }
  lines.push({ label: T('Median woman · man'), value: `${fmtMeasure(ref.female[50])} · ${fmtMeasure(ref.male[50])}` });
  lines.push({ label: T('A step'), value: fmtMeasure(WARP_STEP * warpSd(id)) });
  return lines;
}
function exportWarps(a) {
  if (!canWarp(a)) return null;
  const full = baseReads(a), tabs = VIEW_TABS();
  const put = (e) => (e ? { asked: e.asked, value: e.value, steps: null, ...Object.fromEntries(tabs.map((t) => [t, e.reads[t] == null ? null : { score: e.reads[t], change: e.reads[t] - full[t] }])), margins: e.margins } : null);
  const table = Object.fromEntries(Object.entries(a.warps).map(([id, ends]) => [id, Object.fromEntries(['low', 'high'].map((end) => [end, ends[end] ? { ...put(ends[end]), steps: warpSteps(id, ends[end]) } : null]))]));
  const r = warp.of === a && warp.result && warp.result.of === a ? warp.result : null;
  return {
    step: `${WARP_STEP} standard deviation among benchmark faces, or as far as the change goes`,
    eachWay: table,
    chosen: r ? { measurement: r.measure, from: r.from, ...put(r), steps: warpSteps(r.measure, r), measurementsAfter: r.measures, measuredAgain: r.again || null } : null,
  };
}

// ---- language ------------------------------------------------------------------------------
// Text written once follows the language by itself (i18n.js). What is worked out from the page's
// state is drawn again here: the live read, the rows and results of the analysis, the sweep's status.
let built = false; // the page's own parts exist
for (const l of LANGUAGES) {
  const b = el('button', { type: 'button', lang: l.html, 'aria-pressed': String(l.id === language()), text: l.name }, $('langTabs'));
  b.addEventListener('click', () => {
    for (const x of $('langTabs').children) x.setAttribute('aria-pressed', String(x === b));
    setLanguage(l.id);
  });
}
onLanguage(() => {
  tip.hide();
  if (!built) return; // still starting: what is not yet written will be written in the new language
  renderLive();
  showViewChoice();
  if (analysis) renderAnalysis();
  if (sweepChart) sweepStatus();
});

// ---- boot ------------------------------------------------------------------------------
async function boot() {
  cfg = await (await fetch(ROOT + 'models/models.json')).json();
  extras = await fetch(ROOT + 'models/extras.json').then((r) => (r.ok ? r.json() : null)).catch(() => null);
  for (const m of cfg.models) byId[m.id] = m;
  for (const m of cfg.models) buildModelRow(m);
  if (cfg.second) { $('secondF').textContent = signed(cfg.second.reference.female[50]); $('secondM').textContent = signed(cfg.second.reference.male[50]); }
  ensembleStrip = createStrip($('stripEnsemble'), cfg.ensemble.reference);
  // Who the second crowd is: by the data set's own labels most of its women are made up, and
  // those who are not read like the benchmark's. Said next to the histogram, not in the small print.
  // The same holds on the men's side for facial hair, at about half the size. Each share is set
  // against the benchmark's own, which has no labels and is an estimate (tools/label_shares.py).
  if (cfg.second && cfg.labelShares && (cfg.second.makeup || cfg.second.facialHair)) {
    const k = cfg.second.makeup, h = cfg.second.facialHair, est = cfg.labelShares;
    rich($('secondNote'), () =>
      (k ? T`Mind the make-up: ${hi(pct(1 - k.neither / k.women))} of ${cfg.second.name}'s women are labelled with heavy make-up or lipstick, against an estimated ${hi(pct(est.women.benchmark.estimate))} of benchmark women. Those with both labels read ${hi(signed(k.medianBoth))} at the median; the ${hi(pct(k.neither / k.women))} with neither read ${hi(signed(k.medianNeither))}, about where benchmark women do.` : '') +
      (h ? T` And the facial hair: ${hi(pct(h.with / h.men))} of ${cfg.second.name}'s men are labelled with a beard or stubble, against an estimated ${hi(pct(est.men.benchmark.estimate))} of benchmark men, and read ${hi(signed(h.medianWith))}. The clean-shaven read ${hi(signed(h.medianWithout))}, about where benchmark men do.` : ''));
  }
  // the same read among the second crowd, on the same axis: the two histograms line up
  if (cfg.second) secondStrip = createStrip($('stripSecond'), cfg.second.reference, { compact: true, labels: false, crowd: cfg.second.name, title: (s) => T`Averaged read ${signed(s)}` });
  say($('scoreNote'), () => T('The averaged read is the plain mean of the three models\' scores. ') + T`Scores run from −100, the median man in the benchmark, to +100, the median woman; zero is halfway. A benchmark face is as likely to carry either label a little off zero, at ${signed(cfg.ensemble.even ?? 0, 1)}, and the words Female, Male and On the line (within ${BAND} points) are centred there, for each model on its own such point. ` +
    T("The shaded curves show where the benchmark's men and women fall for each model.") +
    (cfg.second ? T` The line and the smaller histogram under the main one rank the same read among ${cfg.second.women} women and ${cfg.second.men} men in ${T(cfg.second.about)} (${cfg.second.name}): a cleaner frame reads further from zero for anyone, so the benchmark's in-the-wild photos are the easier crowd to rank high in.` : ''));
  if (cfg.stack) {
    const k = cfg.stack, n = (v) => (100 * v).toFixed(1) + '%', part = (id) => (byId[id] ? byId[id].short : T('CLIP embedding'));
    const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
    stackedStrip = createStrip($('stripStacked'), k.reference, { compact: true, labels: false, title: (s) => T`Stacked read ${signed(s)}` });
    const acc = k.accuracy;
    rich($('stackedNote'), () =>
      T`A small linear model over the three outputs and ${byId[k.embedding].short}'s image embedding, fitted on the benchmark and ${acc.otherFaces.toLocaleString('en')} ${acc.otherName} faces together. ` +
      (acc.otherPeople
        ? T`On faces left out of the fit, each person kept whole, it reads ${n(acc.benchmark)} of the benchmark and ${n(acc.other)} of ${acc.otherName} as labelled; the averaged read, ${n(acc.combinedBenchmark)} and ${n(acc.combinedOther)}. `
        : T`On faces left out of the fit it reads ${n(acc.benchmark)} of the benchmark and ${n(acc.other)} of ${acc.otherName} as labelled; the averaged read, ${n(acc.combinedBenchmark)} and ${n(acc.combinedOther)}. `) +
      T`Neither gap shows it is better: a plain average of the three outputs, each calibrated first, reads ${n(acc.averageAloneBenchmark)} of the benchmark as labelled, and on ${acc.otherName} the gap is ${Math.round(mean(acc.errors.combinedOther) - mean(acc.errors.other))} photos of ${acc.otherFaces.toLocaleString('en')}. ` +
      T`It follows people's ratings of faces less closely than the averaged read (rank correlation ${k.ratings.stacked[0].toFixed(2)} against ${k.ratings.combined[0].toFixed(2)}), so take it as a second opinion on which side, not on how far. ` +
      T`Weight: ${Object.entries(k.share).map(([id, v]) => `${part(id)} ${pct(v)}`).join(T(', '))}. ` +
      T`A simulated second capture of the same face typically moves it by ${k.noise.take[0]} points; 1 in 10 moves it by more than ${k.noise.take[1]}.`);
  }
  timeline = createTimeline($('timeline'));
  timeline.draw();
  buildCards();
  buildAnalysisUI();
  buildExtrasUI();
  buildToggleUI();
  buildWarpUI();
  built = true;
  onThemeChange(() => { timeline.draw(); faceMap.redraw(); idleCams(); for (const p of Object.values(ui.cams)) p.redraw(); });
  addEventListener('resize', () => timeline.draw());

  $('btnCamera').addEventListener('click', () => (stream ? stopCamera() : startCamera()));
  $('file').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) usePhoto(f, { explain: true }); });
  bindCrop();
  $('btnExplain').addEventListener('click', () => requestExplain());
  $('btnCamera').disabled = true;

  const landmarks$ = trackerReady = loadLandmarker();
  engine = await connectEngine();
  // ?runners=N sets how many runners the models are spread over (1: one at a time, in the engine's own runtime); ?threads=N, the threads of each
  const asked = new URLSearchParams(location.search), want = {};
  for (const k of ['runners', 'threads']) { const v = parseInt(asked.get(k), 10); if (v > 0) want[k] = v; }
  // a phone, a tablet or a machine short of memory gets one copy of each model: more copies are faster and cost about 0.2 GB each
  want.modest = (navigator.maxTouchPoints > 1 && matchMedia('(pointer: coarse)').matches) || navigator.deviceMemory <= 4;
  const info = engineInfo = await engine.call('init', { config: cfg, want });
  const modelsReady = (async () => {
    for (const id of LOAD_ORDER.filter((x) => byId[x])) {
      const u = ui.models[id];
      say(u.detail, () => T`Loading ${(byId[id].bytes / 1e6).toFixed(0)} MB…`);
      try {
        const got = await engine.call('loadModel', { id }, (ev) => { u.fill.style.width = Math.round(ev.fraction * 100) + '%'; });
        if (got && got.copies && info.copies) info.copies[id] = got.copies; // fewer than planned if a copy could not be made
        loaded.add(id);
        u.loadbar.hidden = true;
        say(u.detail, source ? T('No face in view') : T('Ready')); // the live read rewrites this line
        if (source === 'photo') scorePhoto();
      } catch (err) {
        console.error(err);
        failed.add(id);
        u.loadbar.hidden = true;
        say(u.detail, () => T`Could not load this model: ${err.message}`);
      }
      if (settled()) {
        $('btnExplain').disabled = !landmarks || heavy > 0;
        if (!loaded.size && photoReading) { photoReading = false; renderLive(); } // no model to read it with
        explainPhotoWhenReady();
      }
    }
  })();
  await landmarks$;
  $('btnCamera').disabled = false;
  setStatus(() => T('Ready. Start the camera or pick a photo.'));
  await modelsReady;
  if (!source) setStatus(() => T('Ready. Start the camera or pick a photo.') + (info.threads > 1 || info.runners > 1 ? '' : T(' (Single-threaded here; the analysis takes a little longer.)')));
  return info;
}

const ready = boot().catch((err) => {
  console.error(err);
  setStatus(() => T`Something failed while loading: ${err.message}`);
  throw err;
});

// Console access for experiments: lens.scoreImage(blob), lens.explain(), lens.analysis()
window.lens = {
  ready,
  config: () => cfg,
  language, setLanguage, missingKeys, staticKeys, // lens.setLanguage('zh-TW'); missingKeys(): strings the translation lacks
  engineMode: () => engine && engine.mode,
  engineInfo: () => engineInfo, // { threads, runners, cores, isolated, copies: per model, width: pictures out at once, lanes }
  scoreImage: async (blob) => { await ready; return usePhoto(blob); },
  explain: async () => {
    requestExplain();
    await new Promise((r) => setTimeout(r, 50));
    while (heavy > 0) await new Promise((r) => setTimeout(r, 100));
    return exportAnalysis();
  },
  analysis: exportAnalysis,
  state: () => analysis, // the running analysis as the page holds it
  ahead: () => ahead.list.map((t) => ({ kind: t.kind, baseline: t.baseline, id: t.id, state: t.state })), // the background queue
  liveReads: () => liveReads, // live scores shown so far
  sweep: () => ({ on: sweep.on, now: sweep.now, lost: sweep.lost.slice(), ended: sweep.ended ? sweep.ended() : '', samples: sweep.samples.map((x) => ({ turn: x.turn, bin: x.bin, score: x.score, failed: !!x.failed, margins: x.margins })) }),
  // the same picture scored as a whole frame and as a captured sweep frame (the two must agree)
  sweepCheck: async (blob) => {
    const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
    await setMode('IMAGE');
    const lmk = toPixels(landmarker.detect(bmp), bmp.width, bmp.height);
    if (!lmk) return null;
    const { canvas, M } = alignedStage(bmp, lmk), stage = await createImageBitmap(canvas);
    const whole = await engine.call('score', { image: bmp, landmarks: lmk, ids: [...loaded] }, null, [bmp]);
    const captured = await engine.call('score', { image: stage, landmarks: lmk, Mstage: M, ids: [...loaded] }, null, [stage]);
    return { whole: whole.margins, captured: captured.margins };
  },
  // A photo with each measurement moved, for tools/study_warps.js: the reads of every tab for the
  // photo as it is and after each warp (steps: standard deviations among benchmark faces), the
  // value each warp was steered to and, with `again`, the value measured afresh from landmarks
  // found on the warped picture.
  warps: async (blob, steps = [-1, 1], again = false, only = null) => { // only: measurement ids (default: all); `again` is for shapes
    await ready;
    if (!(await usePhoto(blob)) || !extras) return null;
    const image = await createImageBitmap(photoBitmap), pts3 = points3.slice(), a = { ids: [...loaded], base: null };
    aheadReset(); // the engine is about to hold this photo: work queued for the analysis on show would run on it
    await engine.call('explain', { image, landmarks, points3: pts3, ids: a.ids, baseline: 'blur', sections: [], thumbs: false }, (ev) => { if (ev.type === 'start') { a.base = ev.base; a.stats = toneStats(ev.stage, labelRegions(ev.stageLandmarks, cfg.stage.size)); ev.stage.close(); } }, [image]);
    const from = measureFace(pts3, a.stats), list = warpList().filter((m) => (!only || only.includes(m.id)) && from[m.id] != null && !(again && isTone(m.id)));
    const items = list.flatMap((m) => steps.map((step) => ({ measure: m.id, step, target: from[m.id] + step * warpSd(m.id) })));
    const out = { reads: baseReads(a), measures: Object.fromEntries(list.map((m) => [m.id, from[m.id]])), warps: [] };
    const row = (item, r) => ({ measure: item.measure, step: item.step, value: r.value, from: r.from, steps: (r.value - r.from) / warpSd(item.measure), reads: readsOf(a, r.margins, r.embedding) });
    if (!again) {
      const got = await engine.call('warps', { items: items.map(({ measure, target }) => ({ measure, target })) });
      out.warps = got.results.map((r, i) => row(items[i], r));
      return out;
    }
    await setMode('IMAGE');
    for (const item of items) {
      const r = await engine.call('warp', { measure: item.measure, target: item.target }), keep = points3;
      const found = toPixels(landmarker.detect(r.picture), r.picture.width, r.picture.height); // (sets points3)
      out.warps.push({ ...row(item, r), again: found ? geometry(points3)[item.measure] : null, others: found ? { after: geometry(points3), steered: r.measures } : null });
      points3 = keep;
      r.picture.close();
    }
    // the same pass on the picture as it is: what finding the landmarks afresh on the aligned frame changes by itself
    const plain = await engine.call('custom', { hide: [] }), keep = points3;
    out.againPlain = toPixels(landmarker.detect(plain.picture), plain.picture.width, plain.picture.height) ? geometry(points3) : null;
    points3 = keep;
    plain.picture.close();
    return out;
  },
  // Raw numbers for a photo: margins per isolation view, per hidden region and per glance size,
  // plus the CLIP embedding, the named measurements and the head pose. tools/measure_views.js and
  // tools/measure_extras.js run this over benchmark faces, so every reference curve on the page
  // comes from this exact code.
  measure: async (blob, sections = ['views', 'regions'], only = null) => { // only: model ids to run on the views (default: all loaded)
    await ready;
    const margins = await usePhoto(blob);
    if (!margins) return null;
    const image = await createImageBitmap(photoBitmap), pts3 = points3;
    const out = { margins, views: {}, regions: {}, glance: {}, pose: headPose(pts3) };
    const b64 = (f) => { const u = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let t = ''; for (let i = 0; i < u.length; i += 8192) t += String.fromCharCode.apply(null, u.subarray(i, i + 8192)); return btoa(t); };
    aheadReset(); // the engine is about to hold this photo: work queued for the analysis on show would run on it
    await engine.call('explain', { image, landmarks, points3: pts3, ids: only ? only.filter((id) => loaded.has(id)) : [...loaded], baseline: 'blur', sections, thumbs: false }, (ev) => {
      if (ev.type === 'start') {
        out.tones = toneStats(ev.stage, labelRegions(ev.stageLandmarks, cfg.stage.size));
        out.measures = measureFace(pts3, out.tones);
        out.points3 = Array.from(pts3, (v) => Math.round(v * 100) / 100);
        const clip = Object.values(ev.base).find((b) => b.embedding);
        if (clip) out.embedding = Array.from(clip.embedding);
        ev.stage.close();
      } else if (ev.type === 'view') {
        out.views[ev.id] = ev.margins;
        if (ev.embedding) (out.viewEmb ||= {})[ev.id] = b64(ev.embedding); // base64 of 512 float32, for tools/fit_parts.py
      }
      else if (ev.type === 'outline') (out.outlines ||= {})[ev.id] = { margins: ev.margins, emb: ev.embedding ? b64(ev.embedding) : null };
      else if (ev.type === 'region') {
        out.regions[REGIONS[ev.index].id] = ev.effects;
        if (ev.embedding) (out.regionEmb ||= {})[REGIONS[ev.index].id] = b64(ev.embedding);
      } else if (ev.type === 'glance') {
        out.glance[ev.px] = ev.margins;
        if (ev.embedding) (out.glanceEmb ||= {})[ev.px] = b64(ev.embedding);
      }
    }, [image]);
    return out;
  },
};
