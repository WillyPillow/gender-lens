// One tone measurement of a face given another value, by shading the picture.
//
// The tone measurements (measures.js) compare the mean lightness, or redness, of one part of
// the aligned face with the skin beside it. To move one, the part it is read from is shaded,
// with a soft edge:
//   darker   every pixel by one factor in linear light, which is what a shadow or a pigment
//            does and keeps the texture as it is;
//   lighter  only what is darker than the skin beside it, lifted towards that skin's lightness
//            and never past it. (Making the whole part lighter by one factor leaves a glowing
//            patch, because the skin inside it ends up lighter than the skin around it.)
//   redder   a shift along the red-green axis of CIELAB (a*) at the same lightness;
//   less red the same shift back, but only for what is redder than the skin beside it and
//            only as far as that skin's redness: past it, lips turn green.
// The eyeballs and the inside of the mouth are left out, so the shading lands on lids and lips
// and not on eye whites or teeth.
//
// The amount is found by measuring: the shaded picture is read back exactly as the page reads
// any picture, and the amount is adjusted until that reading is the value asked for, or the
// shading is as strong as allowed (SHADE, RED). Nothing here knows about the models.

import { tones } from './measures.js';

export const TONABLE = ['eyeContrast', 'browContrast', 'lipContrast', 'lipRedness', 'lowerShade'];
export const SHADE = 2; // darker: at most this many times, in linear light. Lighter: at most up to the skin beside it
export const RED = 15; // redder or less red: at most this much, in units of CIELAB a*
export const FEATHER = 1.5; // the soft edge: the standard deviation of its blur, in cells of the region grid

// landmark rings, in order round the opening
const EYE_OPEN_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_OPEN_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
const MOUTH_OPEN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];

// For each measurement: the regions that are shaded (the part the measurement is read from),
// what is spared inside them, the skin it is compared with (as in measures.js, tones()), and
// the kind of shading.
const EDITS = {
  eyeContrast: { regions: ['eyes'], spare: [EYE_OPEN_A, EYE_OPEN_B], skin: ['forehead', 'cheeks', 'nose'], kind: 'shade' },
  browContrast: { regions: ['brows'], skin: ['forehead'], kind: 'shade' },
  lipContrast: { regions: ['lips'], spare: [MOUTH_OPEN], skin: ['cheeks', 'chin', 'upperLip'], kind: 'shade' },
  lipRedness: { regions: ['lips'], spare: [MOUTH_OPEN], skin: ['cheeks', 'chin', 'upperLip'], kind: 'red' },
  lowerShade: { regions: ['upperLip', 'chin', 'jawline'], skin: ['cheeks'], kind: 'shade' },
};

// ---- colour -----------------------------------------------------------------------------------
const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const enc = (v) => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
const TO_LIN = Float64Array.from({ length: 256 }, (_, v) => lin(v));
const DEPTH = 65535, TO_BYTE = Uint8Array.from({ length: DEPTH + 1 }, (_, i) => Math.round(255 * enc(i / DEPTH)));
const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116), back = (t) => (t > 6 / 29 ? t * t * t : (t - 16 / 116) / 7.787);
const byte = (v) => TO_BYTE[v <= 0 ? 0 : v >= 1 ? DEPTH : Math.round(v * DEPTH)];

function inside(poly, x, y) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

// ---- where the shading lands ------------------------------------------------------------------
// How strongly each pixel of the picture is shaded, 0 to 255: the regions, less what is
// spared, with a soft edge. Also the box that holds everything above zero.
function shadeMask(edit, map, index, pts, size) {
  const g = map.grid, cell = map.cell, want = new Uint8Array(256), on = new Float32Array(g * g);
  for (const id of edit.regions) want[index[id]] = 1;
  const spare = (edit.spare || []).map((ring) => ring.map((i) => [pts[3 * i], pts[3 * i + 1]]));
  for (let gy = 0; gy < g; gy++) {
    for (let gx = 0; gx < g; gx++) {
      const i = gy * g + gx;
      if (want[map.labels[i]] && !spare.some((p) => inside(p, (gx + 0.5) * cell, (gy + 0.5) * cell))) on[i] = 1;
    }
  }
  // the soft edge: a Gaussian blur on the grid, rows then columns
  const reachOut = Math.ceil(3 * FEATHER), k = [];
  let sum = 0;
  for (let d = -reachOut; d <= reachOut; d++) { k.push(Math.exp((-d * d) / (2 * FEATHER * FEATHER))); sum += k[k.length - 1]; }
  const pass = (src, dx, dy) => {
    const out = new Float32Array(g * g);
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        let t = 0;
        for (let d = -reachOut; d <= reachOut; d++) {
          const xx = Math.min(g - 1, Math.max(0, x + d * dx)), yy = Math.min(g - 1, Math.max(0, y + d * dy));
          t += k[d + reachOut] * src[yy * g + xx];
        }
        out[y * g + x] = t / sum;
      }
    }
    return out;
  };
  const soft = pass(pass(on, 1, 0), 0, 1);
  // up to the picture's own size, between the centres of the cells
  const mask = new Uint8Array(size * size), box = [size, size, -1, -1];
  for (let y = 0; y < size; y++) {
    const v = Math.min(g - 1, Math.max(0, (y + 0.5) / cell - 0.5)), y0 = Math.floor(v), y1 = Math.min(g - 1, y0 + 1), fy = v - y0;
    for (let x = 0; x < size; x++) {
      const u = Math.min(g - 1, Math.max(0, (x + 0.5) / cell - 0.5)), x0 = Math.floor(u), x1 = Math.min(g - 1, x0 + 1), fx = u - x0;
      const m = Math.round(255 * ((1 - fy) * ((1 - fx) * soft[y0 * g + x0] + fx * soft[y0 * g + x1]) + fy * ((1 - fx) * soft[y1 * g + x0] + fx * soft[y1 * g + x1])));
      if (!m) continue;
      mask[y * size + x] = m;
      if (x < box[0]) box[0] = x; if (x > box[2]) box[2] = x; if (y < box[1]) box[1] = y; if (y > box[3]) box[3] = y;
    }
  }
  return { mask, box };
}

// ---- the shading ------------------------------------------------------------------------------
// The picture shaded by `amount`, which runs from -r.most to r.most; an amount of nothing
// returns the same pixels.
//   shade, amount > 0   a pixel fully inside becomes e^-amount times as bright in linear light
//   shade, amount < 0   a pixel darker than the skin beside the part (r.skin, its luminance) is
//                       lifted that share of the way to it, on a log scale: all the way at -most
//   red, amount > 0     amount is added to the pixel's a*
//   red, amount < 0     a pixel redder than that skin (r.skinA, its a*) loses up to -amount of
//                       its a*, and stops at the skin's
export function tonePixels(rgba, r, amount) {
  const out = new Uint8ClampedArray(rgba);
  if (!amount || r.box[2] < 0) return out;
  const { mask, size, box } = r;
  if (r.kind === 'shade' && amount > 0) {
    const gain = Float64Array.from({ length: 256 }, (_, m) => Math.exp((-amount * m) / 255));
    for (let y = box[1]; y <= box[3]; y++) {
      for (let x = box[0]; x <= box[2]; x++) {
        const m = mask[y * size + x];
        if (!m) continue;
        const o = 4 * (y * size + x), k = gain[m];
        out[o] = byte(TO_LIN[rgba[o]] * k); out[o + 1] = byte(TO_LIN[rgba[o + 1]] * k); out[o + 2] = byte(TO_LIN[rgba[o + 2]] * k);
      }
    }
    return out;
  }
  if (r.kind === 'shade') {
    const share = Math.min(1, -amount / r.most) / 255;
    for (let y = box[1]; y <= box[3]; y++) {
      for (let x = box[0]; x <= box[2]; x++) {
        const m = mask[y * size + x];
        if (!m) continue;
        const o = 4 * (y * size + x), R = TO_LIN[rgba[o]], G = TO_LIN[rgba[o + 1]], B = TO_LIN[rgba[o + 2]];
        const Y = Math.max(1e-4, 0.2126 * R + 0.7152 * G + 0.0722 * B);
        if (Y >= r.skin) continue;
        const k = (r.skin / Y) ** (share * m);
        out[o] = byte(R * k); out[o + 1] = byte(G * k); out[o + 2] = byte(B * k);
      }
    }
    return out;
  }
  for (let y = box[1]; y <= box[3]; y++) {
    for (let x = box[0]; x <= box[2]; x++) {
      const m = mask[y * size + x];
      if (!m) continue;
      const o = 4 * (y * size + x), R = TO_LIN[rgba[o]], G = TO_LIN[rgba[o + 1]], B = TO_LIN[rgba[o + 2]];
      const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047, Y = 0.2126 * R + 0.7152 * G + 0.0722 * B, Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883;
      const fy = f(Y), fz = f(Z), a = 500 * (f(X) - fy);
      if (amount < 0 && a <= r.skinA) continue;
      const fx = fy + (amount < 0 ? Math.max(r.skinA, a + (amount * m) / 255) : a + (amount * m) / 255) / 500; // a* moved, L* and b* as they were
      const X2 = back(fx) * 0.95047, Z2 = back(fz) * 1.08883;
      out[o] = byte(3.2406 * X2 - 1.5372 * Y - 0.4986 * Z2);
      out[o + 1] = byte(-0.9689 * X2 + 1.8758 * Y + 0.0415 * Z2);
      out[o + 2] = byte(0.0557 * X2 - 0.204 * Y + 1.057 * Z2);
    }
  }
  return out;
}

// What can be done to `measure` on this picture. rgba: the aligned frame (size x size); map:
// labelRegions(); index: region id -> label number; pts: its landmarks (x, y, z per landmark, in
// pixels of the picture); stats(rgba): regionTones() of a picture of that size, shrunk to the
// region grid the way the page shrinks it.
export function toneReach(measure, rgba, size, map, index, pts, stats) {
  const edit = EDITS[measure];
  if (!edit) throw new Error(`"${measure}" is not a tone measurement`);
  const read = (px) => tones(stats(px), index), now = stats(rgba), from = tones(now, index)[measure];
  if (from == null) throw new Error('This tone could not be measured on this frame');
  // the skin the part is compared with: its mean lightness L*, as a luminance, and its mean a*
  let L = 0, A = 0, n = 0;
  for (const id of edit.skin) { L += now.L[index[id]]; A += now.a[index[id]]; n += now.n[index[id]]; }
  const skin = back((L / n + 16) / 116), skinA = A / n;
  const most = edit.kind === 'shade' ? Math.log(SHADE) : RED;
  const r = { measure, kind: edit.kind, size, rgba, read, from, most, skin, skinA, ...shadeMask(edit, map, index, pts, size) };
  r.at = (t) => (t ? read(tonePixels(rgba, r, t)) : read(rgba));
  // the measurement rises with the amount: a darker part, redder lips
  r.low = { t: -most, value: Math.min(from, r.at(-most)[measure]) };
  r.high = { t: most, value: Math.max(from, r.at(most)[measure]) };
  r.range = [r.low.value, r.high.value];
  return r;
}

// The amount that takes the measurement to `target` (held within what can be reached), or a
// given amount: the picture, the value it then reads, and every tone as it then is.
export function toneSolve(r, { target = null, amount = null }) {
  const id = r.measure, done = (t, tones = null) => {
    const pixels = tonePixels(r.rgba, r, t), measures = tones || r.read(pixels);
    return { measure: id, amount: t, value: t ? measures[id] : r.from, from: r.from, range: r.range, pixels, measures };
  };
  if (amount != null) return done(Math.min(r.most, Math.max(-r.most, amount)));
  if (target == null || target === r.from) return done(0);
  if (target >= r.high.value) return done(r.high.t);
  if (target <= r.low.value) return done(r.low.t);
  // between the frame as it is and the strongest shading on that side: false position, with the
  // end that keeps being kept given half its weight (Illinois), so it closes in from both sides
  let a = 0, fa = r.from - target, b = target > r.from ? r.most : -r.most, fb = (target > r.from ? r.high.value : r.low.value) - target;
  const close = 1e-4 * (r.range[1] - r.range[0]);
  let best = null, side = 0;
  for (let i = 0; i < 16; i++) {
    const t = b - (fb * (b - a)) / (fb - fa), tones = r.at(t), ft = tones[id] - target;
    if (!best || Math.abs(ft) < Math.abs(best.ft)) best = { t, ft, tones };
    if (Math.abs(ft) <= close) break;
    if (ft * fb < 0) { a = b; fa = fb; side = 0; } else if (side === 1) fa /= 2; else side = 1;
    b = t; fb = ft;
    if (Math.abs(b - a) < 1e-6) break;
  }
  return done(best.t, best.tones);
}
