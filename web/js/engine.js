// Inference and perturbation engine. Runs inside worker.js, or on the main thread if
// workers are unavailable. Nothing here touches the network except to load its own files.
//
// Every frame goes through the same path, live or analysed:
//   camera frame --(similarity transform from 5 landmarks)--> 448px "stage"
//   stage --(per-model crop)--> model input --> margin (+ class-activation map)
// Perturbations are applied to the stage, so all models see the same edited picture.
//
// explain() measures a frame three ways: each part shown alone (VIEWS), each region hidden
// in turn (REGIONS), and the whole frame changed one way at a time (WHAT_IFS). warp() and
// warps() then read it with one facial measurement moved: a shape by warping the picture
// (warp.js), a tone by shading a part of it (tone.js).

import { stageMatrix, cropMatrix, transformPoints, invert, apply, mul } from './geometry.js';
import { REGIONS, VIEWS, labelRegions, maskPixels } from './regions.js';
import { reach, solve, warpPixels } from './warp.js';
import { TONABLE, toneReach, toneSolve } from './tone.js';
import { regionTones } from './measures.js';

class Cancelled extends Error {
  constructor() { super('cancelled'); this.name = 'Cancelled'; }
}

const makeCanvas = (w, h) =>
  typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
const ctx2d = (canvas, readback) => {
  const c = canvas.getContext('2d', readback ? { willReadFrequently: true } : undefined);
  c.imageSmoothingEnabled = true;
  c.imageSmoothingQuality = 'high';
  return c;
};

const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);
const perPixel = (fn) => (px) => { for (let i = 0; i < px.length; i += 4) fn(px, i); };
const toGray = perPixel((p, i) => { p[i] = p[i + 1] = p[i + 2] = 0.299 * p[i] + 0.587 * p[i + 1] + 0.114 * p[i + 2]; });
const gain = (k) => perPixel((p, i) => { p[i] = clamp255(p[i] * k); p[i + 1] = clamp255(p[i + 1] * k); p[i + 2] = clamp255(p[i + 2] * k); });
const contrast = (k) => perPixel((p, i) => { for (let c = 0; c < 3; c++) p[i + c] = clamp255((p[i + c] - 128) * k + 128); });
const tint = (r, b) => perPixel((p, i) => { p[i] = clamp255(p[i] * r); p[i + 2] = clamp255(p[i + 2] * b); });

// "What happens to the score if…" tests. Each changes one thing about the picture.
export const WHAT_IFS = [
  { id: 'gray', group: 'Light and camera', name: 'Black and white', pixels: toGray },
  { id: 'darker', group: 'Light and camera', name: 'Darker', detail: '35% less light', pixels: gain(0.65) },
  { id: 'brighter', group: 'Light and camera', name: 'Brighter', detail: '35% more light', pixels: gain(1.35) },
  { id: 'flat', group: 'Light and camera', name: 'Lower contrast', pixels: contrast(0.6) },
  { id: 'punchy', group: 'Light and camera', name: 'Higher contrast', pixels: contrast(1.4) },
  { id: 'warm', group: 'Light and camera', name: 'Warmer light', pixels: tint(1.12, 0.88) },
  { id: 'cool', group: 'Light and camera', name: 'Cooler light', pixels: tint(0.88, 1.12) },
  { id: 'soft', group: 'Light and camera', name: 'Soft focus', detail: 'a third of the resolution', soften: 3 },
  { id: 'mirror', group: 'Framing', name: 'Mirrored', tweak: { flip: true } },
  { id: 'zoomIn', group: 'Framing', name: 'Closer crop', detail: '15% tighter', tweak: { zoom: 1.15 } },
  { id: 'zoomOut', group: 'Framing', name: 'Wider crop', detail: '15% looser', tweak: { zoom: 1 / 1.15 } },
  { id: 'tiltA', group: 'Framing', name: 'Head tilted 8° one way', tweak: { rotate: -8 } },
  { id: 'tiltB', group: 'Framing', name: 'Head tilted 8° the other way', tweak: { rotate: 8 } },
];

// Glance test: face widths in pixels, largest first. Sharp eyesight resolves about one arc
// minute, so a face about 14 cm wide keeps about GLANCE_METRES / d pixels of detail across it
// when seen from d metres: 32 px is roughly 15 m away, 8 px roughly 60 m.
export const GLANCE = [64, 32, 24, 16, 12, 8, 6];
export const GLANCE_METRES = 480;

async function readAll(res, expected, onProgress) {
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (onProgress) onProgress(Math.min(1, got / (expected || got)));
  }
  const out = new Uint8Array(got);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.length; }
  return out;
}

const failed = (url, res) => new Error(`Could not load ${url.split('/').pop()} (HTTP ${res.status})`);

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw failed(url, res);
  return readAll(res);
}

// Some hosts only serve file types they know, and .onnx / .task are not among them. For those,
// tools/package_artifact.py stores each file as "<name>.wasm": a WebAssembly module whose single
// custom section, named "blob", holds the original bytes. A plain file is used when it is there.
function unpack(bytes) {
  const isWasm = bytes.length > 16 && bytes[0] === 0 && bytes[1] === 0x61 && bytes[2] === 0x73 && bytes[3] === 0x6d;
  if (!isWasm || bytes[8] !== 0) return bytes;
  let p = 9;
  const leb = () => {
    let value = 0, scale = 1, b;
    do { b = bytes[p++]; value += (b & 0x7f) * scale; scale *= 128; } while (b & 0x80);
    return value;
  };
  const end = leb() + p; // section size counts from here
  const nameLength = leb();
  const name = String.fromCharCode(...bytes.subarray(p, p + nameLength));
  return name === 'blob' ? bytes.subarray(p + nameLength, end) : bytes;
}

export async function fetchPacked(url, expected, onProgress) {
  let res = await fetch(url);
  if (!res.ok) res = await fetch(url + '.wasm');
  if (!res.ok) throw failed(url, res);
  return unpack(await readAll(res, expected, onProgress));
}

export function createEngine({ baseUrl }) {
  let cfg = null;
  // id -> { spec, canvas, ctx, copies }. A copy is one loaded network: { lane, infer }, where
  // infer(x, S) runs it on an input laid out by tensorOf, and lane is the runtime it lives in.
  // ONNX Runtime's wasm backend runs one inference at a time, so each runtime is a lane: a queue.
  const models = {};
  // Where the models run. Here, in this thread's own ONNX Runtime (one lane for all of them); or
  // in runners (runner.js), workers with a runtime each. With runners, different models work at
  // the same time, and a heavy model has a copy on several of them, so that several pictures
  // are on their way through it at once. See plan() for how many runners a machine gets.
  let ort = null; // this thread's runtime, when there are no runners
  let runners = []; // each a lane: { call, stop, queue, busy }
  const here = { queue: [], busy: false };
  let holds = []; // per runner, the ids of the models it has a copy of
  let width = 1; // how many pictures an analysis keeps with the models at once
  let job = 0;
  let last = null; // context of the last explained frame, for the follow-ups below

  // Two lanes share the models. A call somebody is waiting for (the live score, an analysis, a
  // picture with parts switched off) takes them as soon as it asks. Work done ahead of time
  // (a map nobody has opened yet) takes one inference at a time, and only while no such call
  // is in flight, so it can add at most one inference of delay to anything else.
  let front = 0;
  const parked = [];
  async function lane(work) {
    front++;
    try { return await work(); } finally { if (--front === 0) for (const go of parked.splice(0)) go(); }
  }
  // A follow-up on the explained frame. ahead: nobody has asked for it yet.
  // work(frame, turn, check): await turn() before each picture, call check() after it.
  // Work done ahead keeps no picture waiting behind another (a flight no wider than the copies
  // there are), so that a call somebody is waiting for finds at most one inference in its way.
  // A newer analysis cancels it; follow-ups never cancel anything themselves.
  async function followUp(ahead, work) {
    if (!last) throw new Error('Explain a frame first');
    if (last.job !== job) throw new Cancelled(); // a newer analysis has started and not yet replaced the frame
    const f = last, mine = job;
    const check = () => { if (mine !== job) throw new Cancelled(); };
    check.how = { stale: () => mine !== job };
    const turn = async () => {
      // Come up for air first: an inference resolves without leaving this task, so a call that
      // arrived meanwhile has not even been seen yet. This is what lets a live score, a toggled
      // picture, a new analysis or a second follow-up in between the inferences of this one.
      await new Promise((go) => setTimeout(go, 0));
      if (ahead) while (front > 0) await new Promise((go) => parked.push(go)); // and stand aside while any is in flight
      check();
    };
    return ahead ? work(f, turn, check) : lane(() => work(f, turn, check));
  }

  const url = (path) => new URL(path, baseUrl).href;

  // How many runners, and which runner holds which model. A model is heavy if its file is a
  // quarter of the largest or more: these are where the time goes. Each runner holds one heavy
  // model, taken in turn; when the runners do not divide evenly, the ones left over hold all of
  // them and take whichever has more waiting. A light model has one copy, where the least is held.
  //
  // By default: a runner for every core, and no fewer than one for each heavy model. On the four
  // cores this was measured on, that beat leaving a core for the page and for this thread, which
  // builds the pictures, and more runners than cores cost memory but no time (see README,
  // "Speed"). It stops at four, or at six where the browser says there is memory for it: each
  // runner past the second takes about 0.2 GB. want.modest (a phone, a tablet, little memory)
  // keeps it to one copy of each model.
  const most = () => (navigator.deviceMemory >= 8 ? 6 : 4);
  function plan(want) {
    const cores = navigator.hardwareConcurrency || 2;
    const bySize = [...cfg.models].sort((a, b) => b.bytes - a.bytes);
    const heavy = bySize.filter((m) => m.bytes >= bySize[0].bytes / 4);
    const least = Math.min(heavy.length, cores);
    const count = want.runners ? Math.min(want.runners, 8) : want.modest ? least : Math.max(least, Math.min(most(), cores));
    return { count, cores, layout: (n) => layout(n, bySize, heavy) };
  }
  function layout(count, bySize, heavy) {
    const whole = count - (count % heavy.length), size = Object.fromEntries(bySize.map((m) => [m.id, m.bytes]));
    const held = Array.from({ length: count }, (_, i) => (i < whole ? [heavy[i % heavy.length].id] : heavy.map((m) => m.id)));
    const load = held.map((ids) => ids.reduce((sum, id) => sum + size[id], 0));
    for (const m of bySize.filter((x) => !heavy.includes(x))) {
      const i = load.indexOf(Math.min(...load));
      held[i].push(m.id);
      load[i] += m.bytes;
    }
    return { held, width: Math.ceil(count / heavy.length) + 1 }; // one more than can run: the next picture waits ready
  }

  function startRunner() {
    const worker = new Worker(new URL('./runner.js', import.meta.url), { type: 'module' });
    const pending = new Map();
    let n = 0, dead = null;
    worker.onmessage = ({ data }) => {
      const p = pending.get(data.n);
      if (!p) return;
      pending.delete(data.n);
      if (data.error) p.reject(new Error(data.error)); else p.resolve(data.result);
    };
    worker.onerror = (e) => {
      e.preventDefault(); // dealt with here: whoever was waiting hears of it, and the other runners carry on
      dead = new Error(e.message || 'a runner failed');
      for (const p of pending.values()) p.reject(dead);
      pending.clear();
    };
    const call = (op, args, transfer = []) => new Promise((resolve, reject) => {
      if (dead) return reject(dead);
      pending.set(++n, { resolve, reject });
      worker.postMessage({ n, op, args }, transfer);
    });
    return { call, queue: [], busy: false, stop: () => worker.terminate() };
  }

  // A lane does one thing at a time, in the order asked. first: ahead of everything that is
  // waiting, behind only what was itself asked for first (the live read does not queue behind
  // the pictures of an analysis).
  function onLane(lane, work, first = false) {
    return new Promise((resolve, reject) => {
      const task = { work, resolve, reject, first };
      if (first) {
        let i = 0;
        while (i < lane.queue.length && lane.queue[i].first) i++;
        lane.queue.splice(i, 0, task);
      } else lane.queue.push(task);
      pump(lane);
    });
  }
  async function pump(lane) {
    if (lane.busy) return;
    lane.busy = true;
    while (lane.queue.length) {
      const task = lane.queue.shift();
      try { task.resolve(await task.work()); } catch (err) { task.reject(err); }
    }
    lane.busy = false;
  }
  const waiting = (lane) => lane.queue.length + (lane.busy ? 1 : 0);

  // want: { runners, threads, modest }. The page passes ?runners= and ?threads= to override the
  // defaults, and modest for a device that should not be asked for more than one copy of a model.
  async function init({ config, want = {} }) {
    cfg = config;
    const p = plan(want), isolated = !!globalThis.crossOriginIsolated; // threads need cross-origin isolation
    const ortUrl = url('vendor/ort/ort.wasm.bundle.min.mjs');
    const wasm = (await fetchBytes(url('vendor/ort/ort-wasm-simd-threaded.wasm'))).buffer;
    const describe = (threads) => ({
      threads, runners: Math.max(1, runners.length), cores: p.cores, isolated, width,
      copies: Object.fromEntries(cfg.models.map((m) => [m.id, runners.length ? holds.filter((h) => h.includes(m.id)).length : 1])),
      // which models keep out of each other's way: with runners each has copies of its own, here they share one runtime
      lanes: Object.fromEntries(cfg.models.map((m, i) => [m.id, runners.length ? i : 0])),
    });
    if (p.count > 1 && typeof Worker !== 'undefined') {
      // the cores are shared out: with room to spare, each runtime also gets threads of its own
      const threads = Math.max(1, Math.min(4, want.threads || (isolated ? Math.floor(p.cores / p.count) : 1), isolated ? 4 : 1));
      const started = Array.from({ length: p.count }, startRunner);
      const up = await Promise.allSettled(started.map((r) => Promise.race([
        r.call('hello').then(() => { const copy = wasm.slice(0); return r.call('init', { ortUrl, wasm: copy, threads }, [copy]); }),
        new Promise((_, no) => setTimeout(() => no(new Error('no answer')), 15000)), // one that cannot start says nothing
      ])));
      runners = started.filter((r, i) => up[i].status === 'fulfilled' || (r.stop(), false));
      if (runners.length < p.count) console.warn(`${p.count - runners.length} of ${p.count} runners did not start:`, up.find((u) => u.status === 'rejected').reason.message);
      if (runners.length > 1) {
        const l = p.layout(runners.length);
        holds = l.held;
        width = l.width;
        return describe(threads);
      }
      for (const r of runners) r.stop();
      runners = [];
    }
    const threads = isolated ? Math.max(1, Math.min(4, want.threads || p.cores)) : 1;
    ort = await import(ortUrl);
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmBinary = wasm;
    width = 1;
    return describe(threads);
  }

  async function loadModel({ id }, emit) {
    const spec = cfg.models.find((m) => m.id === id);
    let bytes = await fetchPacked(url('models/' + spec.file), spec.bytes, (f) => emit && emit({ type: 'progress', id, fraction: f }));
    const canvas = makeCanvas(spec.inputSize, spec.inputSize);
    const model = { spec, canvas, ctx: ctx2d(canvas, true), copies: [] };
    if (runners.length) {
      if (bytes.byteLength !== bytes.buffer.byteLength) bytes = bytes.slice(); // a view into a packed file: send only its own bytes
      const where = runners.filter((_, i) => holds[i].includes(id));
      const made = await Promise.allSettled(where.map((runner, k) => {
        const mine = k < where.length - 1 ? bytes.slice() : bytes; // each takes a copy with it; the last takes the original
        return onLane(runner, () => runner.call('load', { id, bytes: mine }, [mine.buffer]));
      }));
      made.forEach((r, k) => {
        if (r.status === 'fulfilled') model.copies.push({ lane: where[k], infer: (x, S) => where[k].call('run', { id, x, S }) });
        else console.warn(`A copy of ${id} could not be loaded:`, r.reason.message); // too little memory, most likely: the others carry on
      });
      if (!model.copies.length) throw made[0].reason;
    } else {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      model.copies.push({
        lane: here,
        infer: async (x, S) => {
          const out = await session.run({ input: new ort.Tensor('float32', x, [1, 3, S, S]) });
          const r = { margin: out.margin.data[0], cam: Float32Array.from(out.cam.data) };
          if (out.embedding) r.embedding = Float32Array.from(out.embedding.data); // CLIP only: what the linear heads read
          return r;
        },
      });
    }
    models[id] = model;
    return { id, copies: model.copies.length };
  }

  // The same picture through several models at once. start(id) returns a run, or null to leave
  // that model out. Results in the order of ids.
  function together(ids, start) {
    const all = Promise.all(ids.map((id) => start(id)));
    all.catch(() => {}); // whoever awaits it hears of a failure; until then it is nobody's
    return all;
  }

  // Pictures on their way through the models. An analysis sends each picture as soon as it has
  // built it and builds the next meanwhile. No more than `most` are out at once; one that is
  // back makes room at once, whichever it is, so a slow copy of a model holds up only its own
  // picture. The results are reported in the order sent. With most = 1: one picture at a time.
  function flight(most, check) {
    let out = 0, wake = null, failed = null;
    let reported = Promise.resolve(); // every report so far, in order
    const stir = () => { if (wake) { wake(); wake = null; } };
    const back = () => { out--; stir(); };
    return {
      // runs: a promise of the picture's results. report(results) is called when its turn comes.
      async send(runs, report) {
        out++;
        runs.then(back, back);
        reported = reported.then(async () => { const results = await runs; check(); report(results); });
        reported.catch((err) => { failed = failed || err; stir(); });
        while (out >= most && !failed) await new Promise((go) => { wake = go; });
        if (failed) throw failed;
        check();
      },
      all: () => reported,
    };
  }

  const breath = (() => {
    if (typeof MessageChannel === 'undefined') return () => new Promise((go) => setTimeout(go, 0));
    const waiting = [], channel = new MessageChannel(); // no 4 ms floor, unlike a timer
    channel.port1.onmessage = () => { const go = waiting.shift(); if (go) go(); };
    return () => new Promise((go) => { waiting.push(go); channel.port2.postMessage(0); });
  })();

  // One inference of model `id`. paint(ctx, S) draws its input, here and now: once this returns,
  // the caller may change the picture it drew from. The copy of the model with the least waiting
  // takes it. how.first: ahead of what is waiting (see onLane). how.stale(): true once nobody
  // wants the result any more, which is asked just before the inference would start.
  function infer(id, paint, how = {}) {
    const m = models[id], S = m.spec.inputSize;
    paint(m.ctx, S);
    const x = tensorOf(m);
    const go = () => {
      const copy = m.copies.reduce((a, b) => (waiting(b.lane) < waiting(a.lane) ? b : a));
      return onLane(copy.lane, async () => {
        if (how.stale && how.stale()) throw new Cancelled();
        await breath();
        return copy.infer(x, S);
      }, how.first).catch((err) => {
        if (err instanceof Cancelled) throw err;
        if (m.copies.includes(copy)) {
          if (m.copies.length < 2) throw err;
          m.copies = m.copies.filter((c) => c !== copy); // it is not given the next one either
          console.warn(`A copy of ${id} failed and is no longer used:`, err.message);
        }
        return go(); // another copy has it: the same input gives the same output on any of them
      });
    };
    return go();
  }

  const run = (id, source, M, flip, how) => infer(id, (c, S) => {
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = '#000';
    c.fillRect(0, 0, S, S);
    if (flip) c.setTransform(-M[0], M[1], -M[2], M[3], S - M[4], M[5]);
    else c.setTransform(M[0], M[1], M[2], M[3], M[4], M[5]);
    c.drawImage(source, 0, 0);
  }, how);

  // What is on a model's canvas, as the network takes it: 3 x S x S, 0 to 1.
  function tensorOf(m) {
    const S = m.spec.inputSize, n = S * S;
    const d = m.ctx.getImageData(0, 0, S, S).data;
    const x = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      x[i] = d[j] / 255;
      x[n + i] = d[j + 1] / 255;
      x[2 * n + i] = d[j + 2] / 255;
    }
    return x;
  }

  function prepare(image, landmarks, ids, aligned) {
    const st = cfg.stage;
    const Mstage = aligned || stageMatrix(landmarks, st);
    const stage = makeCanvas(st.size, st.size);
    const sctx = ctx2d(stage, true);
    sctx.fillStyle = '#000';
    sctx.fillRect(0, 0, st.size, st.size);
    if (!aligned) sctx.setTransform(Mstage[0], Mstage[1], Mstage[2], Mstage[3], Mstage[4], Mstage[5]);
    sctx.drawImage(image, 0, 0);
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    const crops = {};
    for (const id of ids) crops[id] = cropMatrix(models[id].spec.crop, models[id].spec.inputSize, landmarks, Mstage, st);
    return { stage, sctx, Mstage, crops, landmarks, ids };
  }

  // ---- live scoring ------------------------------------------------------------------
  async function score({ image, landmarks, ids, Mstage }) {
    const t0 = performance.now();
    ids = (ids || Object.keys(models)).filter((id) => models[id]);
    const p = prepare(image, landmarks, ids, Mstage);
    if (image.close) image.close();
    const margins = {}, embeddings = {};
    (await together(ids, (id) => run(id, p.stage, p.crops[id], false, { first: true }))).forEach((r, i) => {
      margins[ids[i]] = r.margin;
      if (r.embedding) embeddings[ids[i]] = r.embedding;
    });
    return { margins, embeddings, ms: performance.now() - t0 };
  }

  // ---- analysis ----------------------------------------------------------------------
  function resample(src, from, to) {
    // repeated halving / doubling gives a smooth result without relying on ctx.filter
    let cur = src, w = from;
    const step = (next) => {
      const n = makeCanvas(next, next);
      ctx2d(n).drawImage(cur, 0, 0, next, next);
      cur = n;
      w = next;
    };
    while (w / 2 >= to) step(w / 2);
    if (w !== to && to < w) step(to);
    while (w * 2 <= from) step(w * 2);
    if (w !== from) step(from);
    return cur;
  }

  function baselineFor(p, kind) {
    const size = cfg.stage.size;
    if (kind === 'flat') {
      const d = p.sctx.getImageData(0, 0, size, size).data;
      let r = 0, g = 0, b = 0;
      for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; b += d[i + 2]; }
      const n = d.length / 4, c = makeCanvas(size, size), cc = ctx2d(c);
      cc.fillStyle = `rgb(${Math.round(r / n)},${Math.round(g / n)},${Math.round(b / n)})`;
      cc.fillRect(0, 0, size, size);
      return c;
    }
    return resample(p.stage, size, 28); // heavy blur: detail gone, local colour kept
  }
  // what a hidden region of the explained frame is replaced with, made once per kind
  const baseOf = (f, kind) => f.baselines[kind] || (f.baselines[kind] = baselineFor(f, kind));

  // Scratch canvases for covering regions of one frame's stage. cover() draws `under`, then
  // covers the regions in `labels` with `paint` (a canvas or a CSS colour); the result is `edited`.
  function coverer(p, map) {
    const size = cfg.stage.size;
    const maskSmall = makeCanvas(map.grid, map.grid), maskCtx = ctx2d(maskSmall);
    const patch = makeCanvas(size, size), patchCtx = ctx2d(patch);
    const edited = makeCanvas(size, size), editedCtx = ctx2d(edited, true);
    const cover = (labels, paint, under = p.stage) => {
      maskCtx.putImageData(new ImageData(maskPixels(map, labels), map.grid, map.grid), 0, 0);
      patchCtx.globalCompositeOperation = 'copy';
      patchCtx.drawImage(maskSmall, 0, 0, size, size); // upscaling feathers the mask edge
      patchCtx.globalCompositeOperation = 'source-in';
      if (typeof paint === 'string') { patchCtx.fillStyle = paint; patchCtx.fillRect(0, 0, size, size); }
      else patchCtx.drawImage(paint, 0, 0);
      editedCtx.globalCompositeOperation = 'copy';
      editedCtx.drawImage(under, 0, 0);
      editedCtx.globalCompositeOperation = 'source-over';
      editedCtx.drawImage(patch, 0, 0);
    };
    return { cover, edited, editedCtx };
  }

  // Region of the stage a model's input covers, as [x0, y0, x1, y1].
  function cropBounds(M, S) {
    const inv = invert(M);
    const pts = [apply(inv, 0, 0), apply(inv, S, 0), apply(inv, 0, S), apply(inv, S, S)];
    return [Math.min(...pts.map((q) => q[0])), Math.min(...pts.map((q) => q[1])), Math.max(...pts.map((q) => q[0])), Math.max(...pts.map((q) => q[1]))];
  }
  const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

  async function explain({ image, landmarks, points3, ids, baseline = 'blur', sections = ['views', 'regions', 'whatifs'], thumbs = true }, emit) {
    const mine = ++job;
    const stale = () => mine !== job, how = { stale };
    const check = () => { if (stale()) throw new Cancelled(); };
    const air = flight(width, check);
    const t0 = performance.now();
    const st = cfg.stage, size = st.size;
    ids = (ids || Object.keys(models)).filter((id) => models[id]);
    const p = prepare(image, landmarks, ids);
    if (image.close) image.close();

    const base = {};
    (await together(ids, (id) => run(id, p.stage, p.crops[id], false, how))).forEach((r, i) => { base[ids[i]] = r; });
    check();
    const stageLandmarks = transformPoints(p.Mstage, landmarks);
    const map = labelRegions(stageLandmarks, size);
    const bounds = Object.fromEntries(ids.map((id) => [id, cropBounds(p.crops[id], models[id].spec.inputSize)]));
    last = { ...p, base, map, bounds, baseline, baselines: {}, job: mine, points: points3 ? stagePoints(points3, p.Mstage) : null, reaches: {}, pixels: null };
    const baseCanvas = baseOf(last, baseline);
    emit({ type: 'start', stage: await createImageBitmap(p.stage), stageLandmarks, crops: p.crops, base, ids });

    const { cover, edited, editedCtx } = coverer(p, map);
    const hide = (labels) => cover(labels, baseCanvas);

    // 1. each part on its own: everything else becomes the mean colour of what is kept
    if (sections.includes('views')) {
      const small = makeCanvas(map.grid, map.grid), smallCtx = ctx2d(small, true);
      smallCtx.drawImage(p.stage, 0, 0, map.grid, map.grid);
      const px = smallCtx.getImageData(0, 0, map.grid, map.grid).data;
      let soft = null, flat = null;
      for (const v of VIEWS) {
        const keep = new Uint8Array(REGIONS.length);
        for (const l of v.keep) keep[l] = 1;
        let r = 0, g = 0, b = 0, n = 0;
        for (let i = 0; i < map.labels.length; i++) {
          if (keep[map.labels[i]]) { r += px[4 * i]; g += px[4 * i + 1]; b += px[4 * i + 2]; n++; }
        }
        const fill = n ? `rgb(${Math.round(r / n)},${Math.round(g / n)},${Math.round(b / n)})` : 'rgb(128,128,128)';
        if (v.soften && !soft) soft = resample(p.stage, size, Math.round(size / v.soften));
        cover(REGIONS.map((_, i) => i).filter((i) => !keep[i]), fill, v.soften ? soft : p.stage);
        if (v.gray) {
          const img = editedCtx.getImageData(0, 0, size, size);
          toGray(img.data);
          editedCtx.putImageData(img, 0, 0);
        }
        const runs = together(ids, (id) => run(id, edited, p.crops[id], false, how));
        const thumb = thumbs ? await createImageBitmap(edited) : null; // what the models were shown, for the page
        await air.send(runs, (rs) => {
          const event = { type: 'view', id: v.id, margins: {} };
          rs.forEach((r, i) => {
            event.margins[ids[i]] = r.margin;
            if (r.embedding) event.embedding = r.embedding; // CLIP's embedding of this view: what the classifiers trained for each part read
          });
          if (thumb) event.thumb = thumb;
          emit(event);
        });
        // A control the page never asks for (tools/fit_parts.py does): the same cut-out with no
        // picture in it. The part is painted in its own mean colour and everything else mid-grey,
        // so only the outline and that colour are left for a model to read.
        if (sections.includes('outlines') && !v.gray) {
          if (!flat) flat = makeCanvas(size, size);
          const fctx = ctx2d(flat);
          fctx.fillStyle = fill;
          fctx.fillRect(0, 0, size, size);
          cover(REGIONS.map((_, i) => i).filter((i) => !keep[i]), 'rgb(128,128,128)', flat);
          await air.send(together(ids, (id) => run(id, edited, p.crops[id], false, how)), (rs) => {
            const outline = { type: 'outline', id: v.id, margins: {} };
            rs.forEach((r, i) => {
              outline.margins[ids[i]] = r.margin;
              if (r.embedding) outline.embedding = r.embedding;
            });
            emit(outline);
          });
        }
      }
    }

    // 2. region ablation: hide one region at a time; contribution = score lost
    if (sections.includes('regions')) {
      for (let r = 0; r < REGIONS.length; r++) {
        hide([r]);
        await air.send(together(ids, (id) => (overlaps(map.boxes[r], bounds[id]) ? run(id, edited, p.crops[id], false, how) : null)), (outs) => {
          const effects = {};
          let embedding = null; // CLIP's embedding with the region hidden (absent when its input does not reach the region)
          outs.forEach((out, i) => {
            effects[ids[i]] = out ? base[ids[i]].margin - out.margin : 0;
            if (out && out.embedding) embedding = out.embedding;
          });
          emit({ type: 'region', index: r, effects, embedding });
        });
      }
    }

    // 3. what-ifs: change in score
    for (const w of sections.includes('whatifs') ? WHAT_IFS : []) {
      let source = p.stage, tweak = null;
      if (w.pixels) {
        const img = p.sctx.getImageData(0, 0, size, size);
        w.pixels(img.data);
        editedCtx.putImageData(img, 0, 0);
        source = edited;
      } else if (w.soften) source = resample(p.stage, size, Math.round(size / w.soften));
      else tweak = w.tweak;
      await air.send(together(ids, (id) => {
        const spec = models[id].spec;
        const M = tweak && (tweak.zoom || tweak.rotate) ? cropMatrix(spec.crop, spec.inputSize, landmarks, p.Mstage, st, tweak) : p.crops[id];
        return run(id, source, M, tweak && tweak.flip, how);
      }), (outs) => {
        const deltas = {};
        let embedding = null;
        outs.forEach((out, i) => {
          deltas[ids[i]] = out.margin - base[ids[i]].margin;
          if (out.embedding) embedding = out.embedding;
        });
        emit({ type: 'whatif', id: w.id, deltas, embedding });
      });
    }

    // 4. glance test: the whole frame again with the face only GLANCE[i] pixels wide, which is
    // about what is left of it at a distance. Detail is removed, then the picture is scaled back up.
    if (sections.includes('glance')) {
      const faceWidth = Math.hypot(stageLandmarks[2 * 454] - stageLandmarks[2 * 234], stageLandmarks[2 * 454 + 1] - stageLandmarks[2 * 234 + 1]);
      for (const px of GLANCE) {
        const n = Math.max(4, Math.round((size * px) / faceWidth));
        const source = n >= size ? p.stage : resample(p.stage, size, n);
        await air.send(together(ids, (id) => run(id, source, p.crops[id], false, how)), (outs) => {
          const margins = {};
          let embedding = null;
          outs.forEach((out, i) => {
            margins[ids[i]] = out.margin;
            if (out.embedding) embedding = out.embedding;
          });
          emit({ type: 'glance', px, margins, embedding });
        });
      }
    }
    await air.all();
    return { ms: performance.now() - t0 };
  }

  // A picture of the user's own making: the explained frame with the regions in `hide` (label
  // numbers) covered, scored by every model. fill 'flat' covers them with the mean colour of
  // what is left, exactly as the part-by-part views do; 'blur' with the heavily blurred frame.
  async function custom({ hide = [], fill = 'flat' }) {
    if (!last) throw new Error('Explain a frame first');
    const { map, stage, crops, ids } = last, size = cfg.stage.size;
    const edited = makeCanvas(size, size), ectx = ctx2d(edited, true);
    ectx.drawImage(stage, 0, 0);
    if (hide.length) {
      let paint;
      if (fill === 'blur') paint = baseOf(last, 'blur');
      else {
        const small = makeCanvas(map.grid, map.grid), sctx = ctx2d(small, true);
        sctx.drawImage(stage, 0, 0, map.grid, map.grid);
        const px = sctx.getImageData(0, 0, map.grid, map.grid).data, gone = new Uint8Array(REGIONS.length);
        for (const l of hide) gone[l] = 1;
        let r = 0, g = 0, b = 0, n = 0;
        for (let i = 0; i < map.labels.length; i++) {
          if (!gone[map.labels[i]]) { r += px[4 * i]; g += px[4 * i + 1]; b += px[4 * i + 2]; n++; }
        }
        paint = n ? `rgb(${Math.round(r / n)},${Math.round(g / n)},${Math.round(b / n)})` : 'rgb(128,128,128)';
      }
      const maskSmall = makeCanvas(map.grid, map.grid), patch = makeCanvas(size, size), pctx = ctx2d(patch);
      ctx2d(maskSmall).putImageData(new ImageData(maskPixels(map, hide), map.grid, map.grid), 0, 0);
      pctx.drawImage(maskSmall, 0, 0, size, size); // upscaling feathers the mask edge
      pctx.globalCompositeOperation = 'source-in';
      if (typeof paint === 'string') { pctx.fillStyle = paint; pctx.fillRect(0, 0, size, size); }
      else pctx.drawImage(paint, 0, 0);
      ectx.drawImage(patch, 0, 0);
    }
    const margins = {};
    let embedding = null;
    (await together(ids, (id) => run(id, edited, crops[id], false, { first: true }))).forEach((out, i) => {
      margins[ids[i]] = out.margin;
      if (out.embedding) embedding = out.embedding;
    });
    return { margins, embedding, picture: await createImageBitmap(edited) };
  }

  // ---- one measurement moved --------------------------------------------------------------
  // The landmarks with depth (x, y, z per landmark, in pixels of the frame) as they lie on the
  // stage. Measurements are ratios of distances, so they come out the same there.
  function stagePoints(points3, M) {
    const out = new Float64Array(points3.length), k = Math.hypot(M[0], M[1]);
    for (let i = 0; i < points3.length; i += 3) {
      const x = points3[i], y = points3[i + 1];
      out[i] = M[0] * x + M[2] * y + M[4]; out[i + 1] = M[1] * x + M[3] * y + M[5]; out[i + 2] = k * points3[i + 2];
    }
    return out;
  }
  // The tones of each region of a picture the size of the stage, read the way the page reads
  // them (main.js, toneStats): shrunk to the region grid by the canvas, then averaged per region.
  const REGION_INDEX = Object.fromEntries(REGIONS.map((r, i) => [r.id, i]));
  let toneFull = null, toneSmall = null;
  function toneStats(rgba, map) {
    const size = cfg.stage.size;
    if (!toneFull) { toneFull = makeCanvas(size, size); toneSmall = makeCanvas(map.grid, map.grid); }
    toneFull.getContext('2d', { willReadFrequently: true }).putImageData(new ImageData(rgba, size, size), 0, 0);
    const g = toneSmall.getContext('2d', { willReadFrequently: true });
    g.drawImage(toneFull, 0, 0, map.grid, map.grid);
    return regionTones(g.getImageData(0, 0, map.grid, map.grid).data, map, REGIONS.length);
  }
  // What can be done to a measurement on the explained frame: worked out once, then kept.
  // A shape is moved by warping the picture (warp.js), a tone by shading a part of it (tone.js).
  function reachOf(f, measure) {
    if (f.reaches[measure]) return f.reaches[measure];
    if (!f.points) throw new Error('This frame came without the landmarks a change of one measurement needs');
    const size = cfg.stage.size;
    if (!TONABLE.includes(measure)) return (f.reaches[measure] = reach(measure, f.points, size));
    if (!f.pixels) f.pixels = f.sctx.getImageData(0, 0, size, size).data;
    return (f.reaches[measure] = toneReach(measure, f.pixels, size, f.map, REGION_INDEX, f.points, (rgba) => toneStats(rgba, f.map)));
  }
  // The explained frame with `measure` moved to `target` (or by `amount` pixels): the picture,
  // and for each model the matrix that takes it to the model's input. The warped face is
  // lined up again from its own moved landmarks, as any other face would be from its own.
  // A tone leaves the landmarks where they are, so the frame's own matrices still hold.
  function warped(f, measure, to) {
    const st = cfg.stage, size = st.size, r = reachOf(f, measure);
    const canvas = makeCanvas(size, size);
    if (TONABLE.includes(measure)) {
      const s = toneSolve(r, to);
      ctx2d(canvas).putImageData(new ImageData(s.pixels, size, size), 0, 0);
      return { canvas, crops: f.crops, told: { measure, value: s.value, from: s.from, range: r.range, amount: s.amount, measures: s.measures } };
    }
    const s = solve(r, to);
    if (!f.pixels) f.pixels = f.sctx.getImageData(0, 0, size, size).data;
    ctx2d(canvas).putImageData(new ImageData(warpPixels(f.pixels, r, s.amount), size, size), 0, 0);
    const n = s.points.length / 3, flat = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) { flat[2 * i] = s.points[3 * i]; flat[2 * i + 1] = s.points[3 * i + 1]; }
    const again = stageMatrix(flat, st), crops = {};
    for (const id of f.ids) crops[id] = mul(cropMatrix(models[id].spec.crop, models[id].spec.inputSize, flat, again, st), again);
    return { canvas, crops, told: { measure, value: s.value, from: s.from, range: r.range, amount: s.amount, measures: s.measures } };
  }
  const readsFrom = (ids, outs) => {
    const margins = {};
    let embedding = null;
    outs.forEach((out, i) => { margins[ids[i]] = out.margin; if (out.embedding) embedding = out.embedding; });
    return { margins, embedding };
  };
  // What a measurement can be moved to on the explained frame, without reading anything.
  async function warpReach({ measure }) {
    if (!last) throw new Error('Explain a frame first');
    const r = reachOf(last, measure);
    return { measure, from: r.from, range: r.range };
  }
  // The explained frame with one measurement moved, read by every model. Returns the value
  // reached (as near the target as the warp allows), every geometric measurement as it then
  // is, the models' outputs and the picture.
  async function warp({ measure, target = null, amount = null }) {
    if (!last) throw new Error('Explain a frame first');
    const f = last, w = warped(f, measure, { target, amount });
    const outs = await together(f.ids, (id) => run(id, w.canvas, w.crops[id], false, { first: true }));
    return { ...w.told, ...readsFrom(f.ids, outs), picture: await createImageBitmap(w.canvas) };
  }
  // Several of those, for the table: items are { measure, target }. One event each:
  // { type: 'warp', index, measure, value, from, range, amount, measures, margins, embedding }.
  async function warps({ items, ahead = false }, emit) {
    return followUp(ahead, async (f, turn, check) => {
      const air = flight(Math.max(1, width - 1), check), all = [];
      for (let index = 0; index < items.length; index++) {
        await turn();
        const w = warped(f, items[index].measure, { target: items[index].target });
        await air.send(together(f.ids, (id) => run(id, w.canvas, w.crops[id], false, check.how)), (outs) => {
          const result = { index, ...w.told, ...readsFrom(f.ids, outs) };
          all[index] = result;
          if (emit) emit({ type: 'warp', ...result });
        });
      }
      await air.all();
      return { results: all };
    });
  }

  // The region ablation of explain(), for the explained frame, with regions hidden another way
  // (baseline 'blur' or 'flat'). Same events as explain(): { type: 'region', index, effects }.
  async function regions({ baseline = 'blur', ahead = false }, emit) {
    return followUp(ahead, async (f, turn, check) => {
      const { cover, edited } = coverer(f, f.map), paint = baseOf(f, baseline), all = [];
      const air = flight(Math.max(1, width - 1), check);
      for (let r = 0; r < REGIONS.length; r++) {
        await turn();
        cover([r], paint);
        await air.send(together(f.ids, (id) => (overlaps(f.map.boxes[r], f.bounds[id]) ? run(id, edited, f.crops[id], false, check.how) : null)), (outs) => {
          const effects = {};
          let embedding = null;
          outs.forEach((out, i) => {
            effects[f.ids[i]] = out ? f.base[f.ids[i]].margin - out.margin : 0;
            if (out && out.embedding) embedding = out.embedding;
          });
          all.push(effects);
          if (emit) emit({ type: 'region', index: r, effects, embedding, baseline });
        });
      }
      await air.all();
      return { baseline, effects: all };
    });
  }

  // Occlusion sensitivity for one model: hide each cell of a grid over the model's own
  // input and record how far the score falls. Slower than the CAM, but assumption-free.
  // baseline: what a hidden cell is replaced with (default: as the frame was explained).
  async function occlusion({ id, grid = 8, baseline, ahead = false }, emit) {
    if (!models[id]) throw new Error('Explain a frame first');
    return followUp(ahead, async (f, turn, check) => {
      const m = models[id], S = m.spec.inputSize, M = f.crops[id];
      const draw = (src) => {
        const c = makeCanvas(S, S), cc = ctx2d(c);
        cc.fillStyle = '#000';
        cc.fillRect(0, 0, S, S);
        cc.setTransform(M[0], M[1], M[2], M[3], M[4], M[5]);
        cc.drawImage(src, 0, 0);
        return c;
      };
      const original = draw(f.stage), hidden = draw(baseOf(f, baseline || f.baseline));
      const out = new Float32Array(grid * grid), cell = S / grid;
      const air = flight(m.copies.length, check);
      for (let i = 0; i < grid * grid; i++) {
        const x = (i % grid) * cell, y = Math.floor(i / grid) * cell;
        await turn();
        const shown = infer(id, (c) => {
          c.setTransform(1, 0, 0, 1, 0, 0);
          c.drawImage(original, 0, 0);
          c.drawImage(hidden, x, y, cell, cell, x, y, cell, cell);
        }, check.how);
        shown.catch(() => {});
        await air.send(shown, (r) => {
          out[i] = f.base[id].margin - r.margin;
          if (emit && (i + 1) % grid === 0) emit({ type: 'progress', id, fraction: (i + 1) / (grid * grid), map: out.slice() });
        });
      }
      await air.all();
      return { id, grid, baseline: baseline || f.baseline, map: out };
    });
  }

  function cancel() {
    job++;
    return {};
  }
  // (cancel() also ends the follow-ups of the explained frame: explain it again to run them.)

  return {
    init, loadModel, regions, occlusion, warps, cancel, ping: async () => ({ ok: true }),
    // calls somebody is waiting for: they hold the lane for as long as they run
    score: (args) => lane(() => score(args)),
    explain: (args, emit) => lane(() => explain(args, emit)),
    custom: (args) => lane(() => custom(args)),
    warp: (args) => lane(() => warp(args)),
    warpReach: (args) => lane(() => warpReach(args)),
  };
}
