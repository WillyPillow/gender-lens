// Warping the aligned frame so that one named measurement takes another value.
//
// Each geometric measurement has a handle: the landmarks that move to change it, how far each
// moves for one pixel of "amount", and the landmarks that are held where they are (the other
// features, and usually the outline of the face). The picture follows the landmarks through a
// smooth field. At any point it is the average of the moves of the landmarks near it, weighted
// by a Gaussian of the distance and fading to nothing away from them; then, twice over at half
// the width, the same average of what that left wrong at the landmarks. So the neighbourhood
// of a moved landmark goes with it, a held one stays, and the skin between them stretches.
//
// The field is worked out once for a frame and a measurement, for an amount of one (reach());
// every other amount is that field times the amount, which makes a new amount cheap: landmarks
// move in straight lines, and solve() finds the amount at which the measurement, taken again
// from the moved landmarks, reaches a target. The amount is limited three ways: no part of the
// picture is stretched or squeezed by more than STRAIN, no two landmarks close more than
// CLOSING of the distance between them (so none can cross), and nothing moves further than
// REACH of the face's width.
//
// Everything here is plain arithmetic on arrays: the page, the engine and tools/ share it.
// Points are x, y, z per landmark (measures.js), in pixels of the picture that is warped.

import { geometry, BROW_A, BROW_B } from './measures.js';

export const STRAIN = 0.5, CLOSING = 0.6, REACH = 0.12;
const LAMBDA = 0.1; // how soon the field lets go, away from every landmark that has a say
const SIGMAS = [0.025, 0.035, 0.05, 0.07, 0.1, 0.14]; // field widths tried, as shares of the face's width
const LEVELS = 3, FINEST = 0.02; // passes over what is left wrong at the landmarks, each at half the width, and the narrowest allowed
const STEP = 3, COARSE = 8; // the field is kept on a grid of this many pixels; the coarse one is for choosing a width

const range = (from, n) => Array.from({ length: n }, (_, i) => from + i);
// "A" is the side of the face on the left of the picture, as in measures.js.
const RING_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], IRIS_A = range(468, 5);
const RING_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466], IRIS_B = range(473, 5);
const EYE_A = [...RING_A, ...IRIS_A], EYE_B = [...RING_B, ...IRIS_B];
const LIPS_UP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], LIPS_LOW_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291];
const LIPS_UP_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], LIPS_LOW_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
const LIPS = [...new Set([...LIPS_UP_OUT, ...LIPS_LOW_OUT, ...LIPS_UP_IN, ...LIPS_LOW_IN])];
const OUTLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const INNER = [...EYE_A, ...EYE_B, ...BROW_A, ...BROW_B, ...LIPS, 168, 6, 1, 2, 4, 129, 358];

// What a handle is written with, for one frame.
function frame(pts) {
  const n = pts.length / 3;
  const at = (i) => [pts[3 * i], pts[3 * i + 1]];
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const centre = (ids) => { let x = 0, y = 0; for (const i of ids) { x += pts[3 * i]; y += pts[3 * i + 1]; } return [x / ids.length, y / ids.length]; };
  const len = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
  const unit = (a, b) => { const d = len(a, b) || 1; return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
  const W = len(at(234), at(454));
  // every landmark within r face widths of landmark i
  const near = (i, r) => { const c = at(i), out = []; for (let j = 0; j < n; j++) if (len(c, at(j)) <= r * W) out.push(j); return out; };
  // every landmark beyond `origin` in direction `dir`
  const beyond = (origin, dir) => { const out = []; for (let j = 0; j < n; j++) { const p = at(j); if ((p[0] - origin[0]) * dir[0] + (p[1] - origin[1]) * dir[1] > 0) out.push(j); } return out; };
  // Moves, as [landmark, dx, dy] for an amount of 1.
  // shift: a group goes as one, by `share`, straight away from `from`.
  const shift = (ids, from, share = 1) => { const u = unit(from, centre(ids)); return ids.map((i) => [i, share * u[0], share * u[1]]); };
  // stretch: each landmark goes along `dir` in proportion to how far along it already is from
  // `origin`; one that is `span` along goes `share`. Landmarks on the origin's side stay put
  // with oneSided, and go the other way without it.
  const stretch = (ids, origin, dir, span, share = 1, oneSided = false) => ids.map((i) => {
    const p = at(i), along = ((p[0] - origin[0]) * dir[0] + (p[1] - origin[1]) * dir[1]) / span;
    const k = share * Math.max(oneSided ? 0 : -1.2, Math.min(1.2, along));
    return [i, k * dir[0], k * dir[1]];
  });
  // across: a pair of landmarks, one on each side of the face, goes apart, each by half; the
  // landmarks near each go with it.
  const across = (a, b, r) => {
    const A = at(a), B = at(b);
    return stretch([...near(a, r), ...near(b, r)], mid(A, B), unit(A, B), len(A, B) / 2, 0.5);
  };
  return { at, mid, centre, len, unit, near, beyond, shift, stretch, across, W };
}

// For each geometric measurement: what moves to make it larger. Whatever else belongs to a
// feature (INNER: eyes, irises, brows, lips, the top and the base of the nose) is held where it
// is, and so is the outline of the face unless the handle is itself on the outline
// (outline: false). The skin between is what stretches. hold: more landmarks to hold; free:
// landmarks to let go with their surroundings after all.
const HANDLES = {
  browHeight: (f) => ({ moves: [...f.shift(BROW_A, f.centre(RING_A)), ...f.shift(BROW_B, f.centre(RING_B))], outline: false }),
  browThickness: (f) => {
    const top = (b) => b.slice(0, 5), bottom = (b) => b.slice(5);
    return { moves: [BROW_A, BROW_B].flatMap((b) => [...f.shift(top(b), f.centre(bottom(b)), 0.5), ...f.shift(bottom(b), f.centre(top(b)), 0.5)]), outline: false };
  },
  eyeHeight: (f) => ({
    moves: [[RING_A, 159, 145], [RING_B, 386, 374]].flatMap(([ring, up, low]) => f.stretch(ring, f.mid(f.at(up), f.at(low)), f.unit(f.at(low), f.at(up)), f.len(f.at(up), f.at(low)) / 2, 0.5)),
    free: [469, 470, 471, 472, 474, 475, 476, 477], // the rim of the iris goes with the lids: only its centre is held
  }),
  eyeWidth: (f) => ({
    moves: [[RING_A, 33, 133], [RING_B, 263, 362]].flatMap(([ring, outer, inner]) => f.stretch(ring, f.mid(f.at(outer), f.at(inner)), f.unit(f.at(inner), f.at(outer)), f.len(f.at(outer), f.at(inner)) / 2, 0.5)),
  }),
  eyeSpan: (f) => ({
    moves: [[RING_A, 33, 133], [RING_B, 263, 362]].flatMap(([ring, outer, inner]) => f.stretch(ring, f.at(inner), f.unit(f.at(inner), f.at(outer)), f.len(f.at(outer), f.at(inner)), 0.5, true)),
  }),
  eyeSpacing: (f) => {
    const a = [...EYE_A, ...BROW_A], b = [...EYE_B, ...BROW_B];
    return { moves: [...f.shift(a, f.centre(b), 0.5), ...f.shift(b, f.centre(a), 0.5)], outline: false, hold: [...f.near(234, 0.04), ...f.near(454, 0.04)], free: [168, 6] };
  },
  noseWidth: (f) => ({ moves: f.across(129, 358, 0.07) }),
  noseLength: (f) => ({ moves: f.shift([...new Set([...f.near(2, 0.06), ...f.near(1, 0.05), ...f.near(129, 0.045), ...f.near(358, 0.045)])], f.at(168)) }),
  mouthWidth: (f) => ({ moves: f.stretch(LIPS, f.mid(f.at(61), f.at(291)), f.unit(f.at(61), f.at(291)), f.len(f.at(61), f.at(291)) / 2, 0.5) }),
  lipFullness: (f) => ({
    moves: [
      ...f.stretch(LIPS_UP_OUT, f.at(13), f.unit(f.at(13), f.at(0)), f.len(f.at(13), f.at(0)), 0.5, true),
      ...f.stretch(LIPS_LOW_OUT, f.at(14), f.unit(f.at(14), f.at(17)), f.len(f.at(14), f.at(17)), 0.5, true),
    ],
  }),
  upperLip: (f) => ({ moves: f.shift(LIPS, f.at(2)) }),
  lowerFace: (f) => {
    const d = f.unit(f.at(2), f.at(152));
    return { moves: f.stretch(f.beyond(f.at(2), d), f.at(2), d, f.len(f.at(2), f.at(152)), 1, true) };
  },
  chinHeight: (f) => {
    const d = f.unit(f.at(17), f.at(152)), lips = new Set(LIPS);
    return { moves: f.stretch(f.beyond(f.at(17), d).filter((i) => !lips.has(i)), f.at(17), d, f.len(f.at(17), f.at(152)), 1, true) };
  },
  chinWidth: (f) => ({ moves: f.across(176, 400, 0.06), outline: false }),
  jawWidth: (f) => ({ moves: f.across(58, 288, 0.05), outline: false, hold: [...f.near(234, 0.04), ...f.near(454, 0.04), 152] }),
  jawAtMouth: (f) => ({ moves: f.across(172, 397, 0.05), outline: false, hold: [...f.near(234, 0.04), ...f.near(454, 0.04), 152] }),
  // a longer face under the eyes makes this one smaller: the amount runs the other way
  widthToLower: (f) => {
    const eyes = f.mid(f.centre([33, 133, 159, 145]), f.centre([263, 362, 386, 374])), d = f.unit(eyes, f.at(152)), fixed = new Set([...EYE_A, ...EYE_B]);
    return { moves: f.stretch(f.beyond(eyes, d).filter((i) => !fixed.has(i)), eyes, d, f.len(eyes, f.at(152)), -1, true) };
  },
  widthToHeight: (f) => ({ moves: f.across(234, 454, 0.06), outline: false }),
};
export const WARPABLE = Object.keys(HANDLES);

// A handle for one frame: { ids, x, y, mx, my, width }. ids: the landmarks with a say; x, y:
// where each is; mx, my: its move for an amount of 1 (zero for one that is held).
export function handle(measure, pts) {
  const f = frame(pts), spec = HANDLES[measure](f), move = new Map();
  for (const i of [...INNER, ...(spec.outline === false ? [] : OUTLINE), ...(spec.hold || [])]) move.set(i, [0, 0]);
  for (const i of spec.free || []) move.delete(i);
  for (const [i, dx, dy] of spec.moves) { const m = move.get(i); move.set(i, m && (m[0] || m[1]) ? [m[0] + dx, m[1] + dy] : [dx, dy]); }
  const ids = [...move.keys()], n = ids.length;
  const x = new Float64Array(n), y = new Float64Array(n), mx = new Float64Array(n), my = new Float64Array(n);
  ids.forEach((i, k) => { x[k] = pts[3 * i]; y[k] = pts[3 * i + 1]; [mx[k], my[k]] = move.get(i); });
  return { measure, ids, x, y, mx, my, width: f.W };
}

// One pass: the weighted average, at (x, y), of the values (vx, vy) the landmarks carry.
function smooth(h, level, x, y, out) {
  const k = -0.5 / (level.s * level.s), cut = 16 * level.s * level.s, n = h.x.length;
  let sx = 0, sy = 0, sw = LAMBDA;
  for (let i = 0; i < n; i++) {
    const ax = x - h.x[i], ay = y - h.y[i], d2 = ax * ax + ay * ay;
    if (d2 > cut) continue;
    const w = Math.exp(k * d2);
    sw += w; sx += w * level.vx[i]; sy += w * level.vy[i];
  }
  out[0] = sx / sw; out[1] = sy / sw;
  return out;
}
// The passes for a field of width sigma: the first carries the moves, each later one what the
// ones before it left wrong at the landmarks.
function passes(h, sigma) {
  const n = h.x.length, levels = [], b = [0, 0];
  let vx = Float64Array.from(h.mx), vy = Float64Array.from(h.my);
  for (let k = 0, s = sigma; k < LEVELS && s >= 0.999 * FINEST * h.width; k++, s /= 2) {
    const level = { s, vx, vy };
    levels.push(level);
    const rx = new Float64Array(n), ry = new Float64Array(n);
    for (let i = 0; i < n; i++) { smooth(h, level, h.x[i], h.y[i], b); rx[i] = vx[i] - b[0]; ry[i] = vy[i] - b[1]; }
    vx = rx; vy = ry;
  }
  return levels;
}
// The field for an amount of one: how far the point at (x, y) goes.
function unitAt(h, levels, x, y, out) {
  let gx = 0, gy = 0;
  const b = [0, 0];
  for (const level of levels) { smooth(h, level, x, y, b); gx += b[0]; gy += b[1]; }
  out[0] = gx; out[1] = gy;
  return out;
}

// The field on a grid of `step` pixels over a size x size picture: gx, gy per node, the box of
// nodes it was worked out for (outside it is zero), the furthest anything goes (far) and the
// steepest it changes from one node to the next, per pixel (steep). Both for an amount of one.
function sample(h, levels, size, step) {
  const n = Math.floor(size / step) + 2, gx = new Float32Array(n * n), gy = new Float32Array(n * n), b = [0, 0];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < h.x.length; i++) {
    if (!h.mx[i] && !h.my[i]) continue;
    x0 = Math.min(x0, h.x[i]); x1 = Math.max(x1, h.x[i]); y0 = Math.min(y0, h.y[i]); y1 = Math.max(y1, h.y[i]);
  }
  const pad = 4 * levels[0].s, clamp = (v) => Math.max(0, Math.min(n - 1, v));
  const box = Number.isFinite(x0) ? [clamp(Math.floor((x0 - pad) / step)), clamp(Math.floor((y0 - pad) / step)), clamp(Math.ceil((x1 + pad) / step)), clamp(Math.ceil((y1 + pad) / step))] : [0, 0, -1, -1];
  let far = 0, steep = 0;
  for (let j = box[1]; j <= box[3]; j++) {
    for (let i = box[0]; i <= box[2]; i++) {
      unitAt(h, levels, i * step, j * step, b);
      gx[j * n + i] = b[0]; gy[j * n + i] = b[1];
      far = Math.max(far, Math.hypot(b[0], b[1]));
    }
  }
  for (let j = box[1]; j < box[3]; j++) {
    for (let i = box[0]; i < box[2]; i++) {
      const k = j * n + i;
      steep = Math.max(steep, Math.abs(gx[k + 1] - gx[k]), Math.abs(gy[k + 1] - gy[k]), Math.abs(gx[k + n] - gx[k]), Math.abs(gy[k + n] - gy[k]));
    }
  }
  return { n, step, size, gx, gy, box, far, steep: steep / step };
}
// The sampled field at any point, between the four nodes around it.
function lookup(f, x, y, out) {
  const u = Math.max(0, Math.min(f.n - 1.001, x / f.step)), v = Math.max(0, Math.min(f.n - 1.001, y / f.step));
  const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, k = j * f.n + i;
  const w00 = (1 - a) * (1 - b), w10 = a * (1 - b), w01 = (1 - a) * b, w11 = a * b;
  out[0] = f.gx[k] * w00 + f.gx[k + 1] * w10 + f.gx[k + f.n] * w01 + f.gx[k + f.n + 1] * w11;
  out[1] = f.gy[k] * w00 + f.gy[k + 1] * w10 + f.gy[k + f.n] * w01 + f.gy[k + f.n + 1] * w11;
  return out;
}

// How far every landmark goes for an amount of one (dx, dy each), and the amount at which two
// of them that are near each other would have closed CLOSING of the distance between them.
function landmarks(h, levels, pts) {
  const n = pts.length / 3, unit = new Float64Array(2 * n), b = [0, 0], near = 0.1 * h.width;
  for (let i = 0; i < n; i++) { unitAt(h, levels, pts[3 * i], pts[3 * i + 1], b); unit[2 * i] = b[0]; unit[2 * i + 1] = b[1]; }
  let closing = Infinity;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = pts[3 * j] - pts[3 * i], dy = pts[3 * j + 1] - pts[3 * i + 1], d = Math.hypot(dx, dy);
      if (d > near || d < 1e-6) continue;
      const rate = Math.abs((unit[2 * j] - unit[2 * i]) * dx + (unit[2 * j + 1] - unit[2 * i + 1]) * dy) / d; // towards or away from each other
      if (rate > 1e-9) closing = Math.min(closing, (CLOSING * d) / rate);
    }
  }
  return { unit, closing };
}
const moved = (pts, unit, t) => {
  const out = Float64Array.from(pts);
  for (let i = 0, n = pts.length / 3; i < n; i++) { out[3 * i] += t * unit[2 * i]; out[3 * i + 1] += t * unit[2 * i + 1]; }
  return out;
};

// What can be done to `measure` on one frame. pts: x, y, z per landmark; size: the picture's
// side. Made once per frame and measurement; solve() and warpPixels() take it from there.
// range: the lowest and highest value the measurement can be given; low, high: the amounts
// (t) that give them; from: its value now.
export function reach(measure, pts, size) {
  const h = handle(measure, pts), from = geometry(pts)[measure];
  // How wide the field is (sigma). A narrow field has to let go of what it moves within a
  // short distance, which is a steep stretch; a wide one takes more of the face along. So: of
  // a few widths, the one with which the measurement can be taken furthest within the limits.
  let best = null;
  for (const share of SIGMAS) {
    const levels = passes(h, share * h.width), steep = sample(h, levels, size, COARSE).steep, marks = landmarks(h, levels, pts);
    const cap = Math.min(steep > 0 ? STRAIN / steep : Infinity, marks.closing, REACH * h.width);
    const gain = Math.abs(geometry(moved(pts, marks.unit, 1))[measure] - from); // for an amount of one
    if (!best || gain * cap > best.score) best = { score: gain * cap, levels, marks, sigma: share * h.width };
  }
  const field = sample(h, best.levels, size, STEP), { unit, closing } = best.marks;
  const cap = Math.min(field.steep > 0 ? STRAIN / field.steep : 0, closing, field.far > 0 ? (REACH * h.width) / field.far : 0);
  const at = (t) => { const points = moved(pts, unit, t); return { t, points, value: geometry(points)[measure] }; };
  let low = at(-cap), high = at(cap);
  if (low.value > high.value) [low, high] = [high, low]; // (a handle is written to make its measurement larger; this holds for one that is not)
  return { measure, pts, size, field, unit, sigma: best.sigma, at, low, high, from, range: [low.value, high.value] };
}

// Move the measurement to `target` (or by `amount` pixels, if given), as near as its reach
// allows. Returns the amount, the value reached, the landmarks after it (points) and every
// geometric measurement taken from them.
export function solve(r, { target = null, amount = null } = {}) {
  let a = r.low, b = r.high, best;
  if (amount != null) best = r.at(Math.max(Math.min(a.t, b.t), Math.min(Math.max(a.t, b.t), amount)));
  else if (target <= a.value) best = a;
  else if (target >= b.value) best = b;
  else {
    // the value rises steadily with the amount: close in on the target from both sides
    for (let round = 0; round < 40 && Math.abs(b.t - a.t) > 1e-4; round++) {
      const guess = a.t + ((target - a.value) * (b.t - a.t)) / (b.value - a.value);
      const m = r.at(round % 3 === 2 ? (a.t + b.t) / 2 : guess);
      if (m.value <= target) a = m; else b = m;
      if (Math.abs(m.value - target) < 1e-7 * Math.abs(target)) break;
    }
    best = Math.abs(a.value - target) <= Math.abs(b.value - target) ? a : b;
  }
  return { measure: r.measure, amount: best.t, value: best.value, from: r.from, range: r.range, points: best.points, measures: geometry(best.points) };
}

// The picture after the warp by `amount`. rgba: size x size pixels; returns the same, warped.
// Each pixel is fetched from where it came from, between the four pixels around that place.
// Where a pixel came from: the place that the field, times the amount, carries to it; found by
// going round a few times, which settles because the field is gentle (STRAIN).
export function warpPixels(rgba, r, amount) {
  const out = new Uint8ClampedArray(rgba), f = r.field, size = r.size, step = 4, n = Math.floor(size / step) + 2;
  if (!amount || f.box[2] < f.box[0]) return out;
  const reachPx = Math.abs(amount) * f.far + step;
  const x0 = Math.max(0, Math.floor(f.box[0] * f.step - reachPx)), y0 = Math.max(0, Math.floor(f.box[1] * f.step - reachPx));
  const x1 = Math.min(size - 1, Math.ceil(f.box[2] * f.step + reachPx)), y1 = Math.min(size - 1, Math.ceil(f.box[3] * f.step + reachPx));
  const bx = new Float32Array(n * n), by = new Float32Array(n * n), g = [0, 0];
  for (let j = Math.floor(y0 / step); j <= Math.min(n - 1, Math.ceil(y1 / step)); j++) {
    for (let i = Math.floor(x0 / step); i <= Math.min(n - 1, Math.ceil(x1 / step)); i++) {
      const px = i * step, py = j * step;
      let sx = px, sy = py;
      for (let round = 0; round < 8; round++) { lookup(f, sx, sy, g); sx = px - amount * g[0]; sy = py - amount * g[1]; }
      bx[j * n + i] = px - sx; by[j * n + i] = py - sy;
    }
  }
  for (let y = y0; y <= y1; y++) {
    const gy = Math.min(n - 2, Math.floor(y / step)), fy = y / step - gy;
    for (let x = x0; x <= x1; x++) {
      const gx = Math.min(n - 2, Math.floor(x / step)), fx = x / step - gx, i = gy * n + gx;
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
      const dx = bx[i] * w00 + bx[i + 1] * w10 + bx[i + n] * w01 + bx[i + n + 1] * w11;
      const dy = by[i] * w00 + by[i + 1] * w10 + by[i + n] * w01 + by[i + n + 1] * w11;
      if (dx * dx + dy * dy < 1e-4) continue; // has not moved: the copy stands
      const sx = Math.max(0, Math.min(size - 1.001, x - dx)), sy = Math.max(0, Math.min(size - 1.001, y - dy));
      const px = Math.floor(sx), py = Math.floor(sy), ax = sx - px, ay = sy - py, s = 4 * (py * size + px), o = 4 * (y * size + x);
      for (let ch = 0; ch < 3; ch++) {
        out[o + ch] = (rgba[s + ch] * (1 - ax) + rgba[s + 4 + ch] * ax) * (1 - ay) + (rgba[s + 4 * size + ch] * (1 - ax) + rgba[s + 4 * size + 4 + ch] * ax) * ay;
      }
    }
  }
  return out;
}
