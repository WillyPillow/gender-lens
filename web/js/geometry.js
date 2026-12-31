// Geometry shared by the page and the inference engine. Mirrors tools/calibrate.py.
//
// Affine matrices are [a, b, c, d, e, f] in canvas order:
//   x' = a*x + c*y + e
//   y' = b*x + d*y + f
// Landmarks are flat Float32Arrays of x,y pairs.

export const N_MESH = 468; // face mesh points; 468..477 are the irises

export function mul(A, B) {
  // apply B, then A
  return [
    A[0] * B[0] + A[2] * B[1],
    A[1] * B[0] + A[3] * B[1],
    A[0] * B[2] + A[2] * B[3],
    A[1] * B[2] + A[3] * B[3],
    A[0] * B[4] + A[2] * B[5] + A[4],
    A[1] * B[4] + A[3] * B[5] + A[5],
  ];
}

export function invert(M) {
  const det = M[0] * M[3] - M[1] * M[2];
  const a = M[3] / det, b = -M[1] / det, c = -M[2] / det, d = M[0] / det;
  return [a, b, c, d, -(a * M[4] + c * M[5]), -(b * M[4] + d * M[5])];
}

export function apply(M, x, y) {
  return [M[0] * x + M[2] * y + M[4], M[1] * x + M[3] * y + M[5]];
}

export function transformPoints(M, pts) {
  const out = new Float32Array(pts.length);
  for (let i = 0; i < pts.length; i += 2) {
    out[i] = M[0] * pts[i] + M[2] * pts[i + 1] + M[4];
    out[i + 1] = M[1] * pts[i] + M[3] * pts[i + 1] + M[5];
  }
  return out;
}

// Least-squares similarity transform (rotation, uniform scale, translation; no mirroring)
// taking src points onto dst points. Both are arrays of [x, y].
export function similarity(src, dst) {
  const n = src.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let dot = 0, cross = 0, norm = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i][0] - sx, py = src[i][1] - sy, qx = dst[i][0] - dx, qy = dst[i][1] - dy;
    dot += px * qx + py * qy;
    cross += px * qy - py * qx;
    norm += px * px + py * py;
  }
  const c = dot / norm, s = cross / norm;
  return [c, s, -s, c, dx - (c * sx - s * sy), dy - (s * sx + c * sy)];
}

// image px -> stage px. The stage is FairFace's own crop frame with extra context around it.
export function stageMatrix(lmk, stage) {
  const src = stage.landmarks.map((i) => [lmk[2 * i], lmk[2 * i + 1]]);
  const M = similarity(src, stage.template);
  const pad = (stage.size - stage.frame) / 2;
  M[4] += pad;
  M[5] += pad;
  return M;
}

// stage px -> model input px, for one model's crop spec.
// `tweak` = { zoom, rotate (degrees) } perturbs the framing about the crop centre.
export function cropMatrix(spec, size, lmk, Mstage, stage, tweak) {
  let M;
  if (spec.type === 'template') {
    const s = size / (stage.frame * spec.scale);
    const c = stage.size / 2;
    M = [s, 0, 0, s, size / 2 - c * s, size / 2 - c * s];
  } else {
    // unrotated square around the face box, in image space
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < N_MESH; i++) {
      const x = lmk[2 * i], y = lmk[2 * i + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    const lw = x1 - x0, lh = y1 - y0, k = spec.k;
    const cx = (x0 + x1) / 2 + k.dx * lw, cy = (y0 + y1) / 2 + k.dy * lh;
    const s = size / (Math.max(k.w * lw, k.h * lh) * spec.scale);
    M = mul([s, 0, 0, s, size / 2 - cx * s, size / 2 - cy * s], invert(Mstage));
  }
  if (tweak && (tweak.zoom || tweak.rotate)) {
    const z = tweak.zoom || 1, r = ((tweak.rotate || 0) * Math.PI) / 180, h = size / 2;
    const c = z * Math.cos(r), s = z * Math.sin(r);
    M = mul([c, s, -s, c, h - (c * h - s * h), h - (s * h + c * h)], M);
  }
  return M;
}

// ---- scores -------------------------------------------------------------------------
// The "read score" puts every model on one scale: -100 is the median benchmark man,
// +100 the median benchmark woman.
export function readScore(model, margin) {
  const f = model.reference.female[50], m = model.reference.male[50];
  return ((margin - (f + m) / 2) / ((f - m) / 2)) * 100;
}
export function scorePerMargin(model) {
  return 200 / (model.reference.female[50] - model.reference.male[50]);
}
export function probability(model, margin) {
  return 1 / (1 + Math.exp(-(model.calibration.a * margin + model.calibration.b)));
}
// The stacked read: a small linear model over the three margins and the image-text model's
// embedding (tools/fit_stack.py --write), on the same -100/+100 scale. Null until it has all of them.
export function stackedScore(stack, margins, embedding) {
  const w = stack && stack.embeddingWeights;
  if (!w || !embedding || embedding.length !== w.length) return null;
  let z = stack.bias, dot = 0, norm = 0;
  for (const id of stack.ids) {
    if (!Number.isFinite(margins[id])) return null;
    z += stack.weights[id] * margins[id];
  }
  for (let i = 0; i < w.length; i++) { dot += w[i] * embedding[i]; norm += embedding[i] * embedding[i]; }
  z += dot / (Math.sqrt(norm) || 1);
  return ((z - stack.mid) / stack.half) * 100;
}
// Share of a reference group scoring below `value`; `quantiles` holds percentiles 0..100.
export function shareBelow(quantiles, value) {
  if (value <= quantiles[0]) return 0;
  if (value >= quantiles[100]) return 1;
  let lo = 0, hi = 100;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (quantiles[mid] <= value) lo = mid; else hi = mid;
  }
  const span = quantiles[hi] - quantiles[lo];
  return (lo + (span > 0 ? (value - quantiles[lo]) / span : 0)) / 100;
}
