// Checks of web/js/warp.js on real landmarks, as the engine uses it (points on the 448 px stage).
//
//   node tools/check_warp.mjs tools/.cache/views/extras_faces.jsonl [faces=5]
//
// The file is the output of tools/measure_extras.js: one JSON line per face with `points3`.
// For every face and every warpable measurement:
//   1. an amount of nothing changes neither the values nor a single pixel;
//   2. the range that can be reached holds the value now, and targets inside it are hit;
//   3. targets outside it stop at its ends;
//   4. at the ends, the stretch and the furthest move are within STRAIN and REACH;
//   5. pixels follow landmarks: a picture whose pixels encode their own coordinates shows, at
//      each moved landmark's new place, what was at its old place;
//   6. the corners of the picture are untouched.
import fs from 'node:fs';
import assert from 'node:assert';
import { WARPABLE, solve, reach, warpPixels, STRAIN, REACH } from '../web/js/warp.js';
import { geometry } from '../web/js/measures.js';
import { stageMatrix } from '../web/js/geometry.js';

const file = process.argv[2], limit = Number(process.argv[3] || 5);
const cfg = JSON.parse(fs.readFileSync(new URL('../web/models/models.json', import.meta.url)));
const faces = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)).filter((r) => r.points3).slice(0, limit);
const size = cfg.stage.size, coded = new Uint8ClampedArray(size * size * 4);
for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { const o = 4 * (y * size + x); coded[o] = x / 2; coded[o + 1] = y / 2; coded[o + 3] = 255; }

// the landmarks as they lie on the stage (engine.js, stagePoints)
function onStage(points3) {
  const n = points3.length / 3, flat = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) { flat[2 * i] = points3[3 * i]; flat[2 * i + 1] = points3[3 * i + 1]; }
  const M = stageMatrix(flat, cfg.stage), k = Math.hypot(M[0], M[1]), out = new Float64Array(points3.length);
  for (let i = 0; i < points3.length; i += 3) {
    out[i] = M[0] * points3[i] + M[2] * points3[i + 1] + M[4]; out[i + 1] = M[1] * points3[i] + M[3] * points3[i + 1] + M[5]; out[i + 2] = k * points3[i + 2];
  }
  return out;
}

let checks = 0, worstPix = 0, worstTarget = 0, worstStrain = 0, worstFar = 0, worstScale = 0;
for (const face of faces) {
  const raw = Float64Array.from(face.points3), p = onStage(raw), g0 = geometry(p), W = Math.hypot(p[3 * 234] - p[3 * 454], p[3 * 234 + 1] - p[3 * 454 + 1]);
  for (const id of WARPABLE) worstScale = Math.max(worstScale, Math.abs(g0[id] - geometry(raw)[id])); // measurements do not depend on where the face lies
  for (const id of WARPABLE) {
    const r = reach(id, p, size);
    assert.ok(Math.abs(solve(r, { amount: 0 }).value - g0[id]) < 1e-12, 'zero value ' + id);
    assert.deepStrictEqual(warpPixels(coded, r, 0), coded, 'zero pixels ' + id);
    assert.ok(r.range[0] <= g0[id] + 1e-12 && r.range[1] >= g0[id] - 1e-12, 'range holds the value now ' + id);
    for (const f of [0.15, 0.5, 0.85]) {
      const target = r.range[0] + f * (r.range[1] - r.range[0]), s = solve(r, { target });
      worstTarget = Math.max(worstTarget, Math.abs(s.value - target) / Math.abs(target));
      assert.ok(Math.abs(geometry(s.points)[id] - s.value) < 1e-12, 'value is that of the moved landmarks ' + id);
    }
    assert.strictEqual(solve(r, { target: r.range[1] + 1 }).value, r.range[1]);
    assert.strictEqual(solve(r, { target: r.range[0] - 1 }).value, r.range[0]);
    const most = Math.max(Math.abs(r.low.t), Math.abs(r.high.t));
    worstStrain = Math.max(worstStrain, most * r.field.steep);
    worstFar = Math.max(worstFar, (most * r.field.far) / W);
    const end = solve(r, { target: r.range[1] }), out = warpPixels(coded, r, end.amount);
    for (let i = 0; i < p.length / 3; i++) {
      const nx = end.points[3 * i], ny = end.points[3 * i + 1], ox = p[3 * i], oy = p[3 * i + 1];
      if (nx < 2 || ny < 2 || nx > size - 3 || ny > size - 3 || Math.hypot(nx - ox, ny - oy) < 0.5) continue;
      const o = 4 * (Math.round(ny) * size + Math.round(nx));
      worstPix = Math.max(worstPix, Math.hypot(out[o] * 2 - (ox + Math.round(nx) - nx), out[o + 1] * 2 - (oy + Math.round(ny) - ny)));
      checks++;
    }
    for (const [x, y] of [[0, 0], [size - 1, 0], [0, size - 1], [size - 1, size - 1]]) { const o = 4 * (y * size + x); assert.strictEqual(out[o], coded[o]); assert.strictEqual(out[o + 1], coded[o + 1]); }
  }
}
console.log(faces.length, 'faces,', WARPABLE.length, 'measurements each');
console.log('measurements on the stage against the frame: largest difference', worstScale.toExponential(1));
console.log('worst miss of a target inside the range (relative):', worstTarget.toExponential(1));
console.log('largest stretch at the ends:', worstStrain.toFixed(3), `(limit ${STRAIN})`, '| furthest move, in face widths:', worstFar.toFixed(3), `(limit ${REACH})`);
console.log('pixels follow landmarks:', checks, 'landmarks checked, worst error', worstPix.toFixed(2), 'px (the coded picture stores a coordinate to 2 px)');
assert.ok(worstScale < 1e-9 && worstTarget < 1e-5 && worstStrain <= STRAIN + 1e-9 && worstFar <= REACH + 1e-9 && worstPix < 4);
console.log('all passed');
