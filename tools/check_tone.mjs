// Checks of web/js/tone.js: real landmarks, as the engine uses them (on the 448 px stage), and
// a made-up picture, because the benchmark photos are not kept. The picture has skin with a
// light gradient and grain, darker brows and eye areas, redder lips and a shaded lower face, so
// every tone can go both ways.
//
//   node tools/check_tone.mjs tools/.cache/views/extras_faces.jsonl [faces=5]
//
// For every face and every tone measurement:
//   1. an amount of nothing changes neither the value nor a single pixel;
//   2. the value never falls as the amount rises, and the range holds the value now;
//   3. targets inside the range are hit, and targets outside it stop at its ends;
//   4. nothing outside the shaded part changes, and eyeballs take less shading than lids;
//   5. darker: no pixel gets lighter. Lighter: no pixel gets darker, and none that changed ends
//      lighter than the skin beside the part;
//   6. redder: lightness stays. Less red: no pixel ends less red than the skin beside the part.
import fs from 'node:fs';
import assert from 'node:assert';
import { TONABLE, toneReach, toneSolve, tonePixels } from '../web/js/tone.js';
import { regionTones, tones } from '../web/js/measures.js';
import { REGIONS, labelRegions } from '../web/js/regions.js';
import { stageMatrix } from '../web/js/geometry.js';

const file = process.argv[2], limit = Number(process.argv[3] || 5);
const cfg = JSON.parse(fs.readFileSync(new URL('../web/models/models.json', import.meta.url)));
const faces = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)).filter((r) => r.points3).slice(0, limit);
const size = cfg.stage.size, INDEX = Object.fromEntries(REGIONS.map((r, i) => [r.id, i]));

function onStage(points3) {
  const n = points3.length / 3, flat = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) { flat[2 * i] = points3[3 * i]; flat[2 * i + 1] = points3[3 * i + 1]; }
  const M = stageMatrix(flat, cfg.stage), k = Math.hypot(M[0], M[1]), out = new Float64Array(points3.length);
  for (let i = 0; i < points3.length; i += 3) {
    out[i] = M[0] * points3[i] + M[2] * points3[i + 1] + M[4]; out[i + 1] = M[1] * points3[i] + M[3] * points3[i + 1] + M[5]; out[i + 2] = k * points3[i + 2];
  }
  return out;
}
// the made-up picture: a colour for each region, a gradient of light from one side, and grain
const TINT = { background: [90, 110, 130], hair: [40, 30, 25], sides: [70, 55, 45], neck: [170, 125, 100], forehead: [205, 160, 135], brows: [120, 90, 75], eyes: [150, 115, 100], nose: [200, 150, 125], cheeks: [200, 150, 128], upperLip: [180, 135, 115], lips: [175, 95, 95], chin: [182, 136, 116], jawline: [172, 128, 108] };
function picture(map) {
  const rgba = new Uint8ClampedArray(size * size * 4);
  let seed = 12345;
  const noise = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296 - 0.5; };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const k = map.labels[Math.min(map.grid - 1, Math.floor(y / map.cell)) * map.grid + Math.min(map.grid - 1, Math.floor(x / map.cell))];
      const c = TINT[REGIONS[k].id], light = 0.8 + (0.4 * x) / size, grain = 1 + 0.5 * noise(), o = 4 * (y * size + x);
      rgba[o] = c[0] * light * grain; rgba[o + 1] = c[1] * light * grain; rgba[o + 2] = c[2] * light * grain; rgba[o + 3] = 255;
    }
  }
  return rgba;
}
// shrunk to the region grid as a canvas shrinks by two: the mean of each 2 x 2 block
function stats(rgba, map) {
  const g = map.grid, k = size / g, small = new Uint8ClampedArray(g * g * 4);
  for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) for (let c = 0; c < 4; c++) {
    let t = 0;
    for (let dy = 0; dy < k; dy++) for (let dx = 0; dx < k; dx++) t += rgba[4 * ((y * k + dy) * size + x * k + dx) + c];
    small[4 * (y * g + x) + c] = Math.round(t / (k * k));
  }
  return regionTones(small, map, REGIONS.length);
}
const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
const lum = (px, o) => 0.2126 * lin(px[o]) + 0.7152 * lin(px[o + 1]) + 0.0722 * lin(px[o + 2]);
const lab = (px, o) => { const R = lin(px[o]), G = lin(px[o + 1]), B = lin(px[o + 2]), Y = 0.2126 * R + 0.7152 * G + 0.0722 * B; return [116 * f(Y) - 16, 500 * (f((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047) - f(Y))]; };
const inside = (poly, x, y) => { let hit = false; for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) { const [xi, yi] = poly[i], [xj, yj] = poly[j]; if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit; } return hit; };
const EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];

let worstTarget = 0, changed = 0, runs = 0, reached = 0;
for (const face of faces) {
  const pts = onStage(Float64Array.from(face.points3)), flat = new Float32Array((pts.length / 3) * 2);
  for (let i = 0; i < pts.length / 3; i++) { flat[2 * i] = pts[3 * i]; flat[2 * i + 1] = pts[3 * i + 1]; }
  const map = labelRegions(flat, size), rgba = picture(map), read = (px) => stats(px, map);
  for (const id of TONABLE) {
    const r = toneReach(id, rgba, size, map, INDEX, pts, read), width = r.range[1] - r.range[0];
    // 1
    const zero = toneSolve(r, { amount: 0 });
    assert.strictEqual(zero.value, r.from); assert.deepStrictEqual(zero.pixels, rgba, 'zero pixels ' + id);
    // 2
    assert.ok(r.range[0] <= r.from && r.from <= r.range[1] && width > 0, 'range holds the value now ' + id);
    let last = -Infinity;
    for (let i = 0; i <= 8; i++) { const v = r.at(-r.most + (2 * r.most * i) / 8)[id]; assert.ok(v >= last - 1e-9, `rises with the amount ${id}`); last = v; }
    // 3
    for (const share of [0.15, 0.5, 0.85]) {
      const target = r.range[0] + share * width, s = toneSolve(r, { target });
      worstTarget = Math.max(worstTarget, Math.abs(s.value - target) / width);
      assert.strictEqual(tones(read(s.pixels), INDEX)[id], s.value, 'the value is that of the shaded picture, measured afresh ' + id);
      runs++;
    }
    assert.strictEqual(toneSolve(r, { target: r.range[1] + 1 }).amount, r.most);
    assert.strictEqual(toneSolve(r, { target: r.range[0] - 1 }).amount, -r.most);
    reached += width;
    // 4, 5, 6: both ends against the picture as it is
    const eye = EYE_A.map((i) => [pts[3 * i], pts[3 * i + 1]]);
    let inEye = 0, nEye = 0, onLid = 0, nLid = 0;
    for (const [name, t] of [['down', -r.most], ['up', r.most]]) {
      const out = tonePixels(rgba, r, t);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const o = 4 * (y * size + x), m = r.mask[y * size + x], same = out[o] === rgba[o] && out[o + 1] === rgba[o + 1] && out[o + 2] === rgba[o + 2];
        if (!m) { assert.ok(same, `nothing changes outside the shaded part (${id} ${name})`); continue; }
        if (same) continue;
        changed++;
        const before = lum(rgba, o), after = lum(out, o), slack = 0.004 + 0.02 * after; // a step of one in 255, in linear light
        if (r.kind === 'shade' && t > 0) assert.ok(after <= before + 1e-12, 'darker never lightens ' + id);
        if (r.kind === 'shade' && t < 0) { assert.ok(after >= before - 1e-12, 'lighter never darkens ' + id); assert.ok(after <= r.skin + slack, `lighter stops at the skin beside the part (${id}: ${after.toFixed(4)} against ${r.skin.toFixed(4)})`); }
        if (r.kind === 'red') {
          const [L0, a0] = lab(rgba, o), [L1, a1] = lab(out, o);
          if (out[o] > 0 && out[o] < 255 && out[o + 1] > 0 && out[o + 1] < 255 && out[o + 2] > 0 && out[o + 2] < 255) assert.ok(Math.abs(L1 - L0) < 1.5, `redness leaves lightness alone (${id}: ${L0.toFixed(1)} to ${L1.toFixed(1)})`);
          if (t < 0) assert.ok(a1 >= r.skinA - 1.5 && a1 <= a0 + 1.5, `less red stops at the skin beside the part (${id}: ${a1.toFixed(1)} against ${r.skinA.toFixed(1)})`);
          if (t > 0) assert.ok(a1 >= a0 - 1.5, 'redder never loses red ' + id);
        }
      }
    }
    if (id === 'eyeContrast') {
      const k = INDEX.eyes;
      for (let gy = 0; gy < map.grid; gy++) for (let gx = 0; gx < map.grid; gx++) {
        if (map.labels[gy * map.grid + gx] !== k) continue;
        const x = (gx + 0.5) * map.cell, y = (gy + 0.5) * map.cell, m = r.mask[Math.floor(y) * size + Math.floor(x)];
        if (x > size / 2 === eye[0][0] > size / 2) { if (inside(eye, x, y)) { inEye += m; nEye++; } else { onLid += m; nLid++; } }
      }
      if (nEye > 4) assert.ok(inEye / nEye < onLid / nLid, `eyeballs take less shading than lids (${(inEye / nEye).toFixed(0)} against ${(onLid / nLid).toFixed(0)} of 255)`);
    }
  }
}
console.log(faces.length, 'faces,', TONABLE.length, 'tones each, on a made-up picture laid out by each face\'s own landmarks');
console.log('worst miss of a target inside the range, as a share of the range:', worstTarget.toExponential(1), `(${runs} targets)`);
console.log('pixels checked that changed at the two ends:', changed);
assert.ok(worstTarget < 5e-4);
console.log('all passed');
