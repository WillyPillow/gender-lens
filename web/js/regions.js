// Splits the aligned stage image into named facial regions using the MediaPipe mesh.
// Every stage pixel gets exactly one label, so region effects partition the picture.

// MediaPipe face-mesh index sets (the standard contour definitions).
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
const BROW_A = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const BROW_B = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115, 48, 64];
const NOSE_BASE = [98, 97, 2, 326, 327];
const UPPER_LIP_TOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291];
const LOWER_LIP_BOTTOM = [146, 91, 181, 84, 17, 314, 405, 321, 375];
const CHIN_TIP = [176, 148, 152, 377, 400];

export const REGIONS = [
  { id: 'background', name: 'Background', group: 'context' },
  { id: 'hair', name: 'Hair & hairline', group: 'context' },
  { id: 'sides', name: 'Ears & side hair', group: 'context' },
  { id: 'neck', name: 'Neck & shoulders', group: 'context' },
  { id: 'forehead', name: 'Forehead', group: 'face' },
  { id: 'brows', name: 'Eyebrows', group: 'face' },
  { id: 'eyes', name: 'Eyes', group: 'face' },
  { id: 'nose', name: 'Nose', group: 'face' },
  { id: 'cheeks', name: 'Cheeks', group: 'face' },
  { id: 'upperLip', name: 'Upper lip', group: 'face' },
  { id: 'lips', name: 'Lips', group: 'face' },
  { id: 'chin', name: 'Chin', group: 'face' },
  { id: 'jawline', name: 'Jawline', group: 'face' },
];
const L = Object.fromEntries(REGIONS.map((r, i) => [r.id, i]));
export const FACE_LABELS = REGIONS.map((r, i) => (r.group === 'face' ? i : -1)).filter((i) => i >= 0);
export const CONTEXT_LABELS = REGIONS.map((r, i) => (r.group === 'context' ? i : -1)).filter((i) => i >= 0);

// Views that show one part of the picture on its own, with everything else replaced by a flat
// colour. Deleting a single region barely moves a confident read, because the rest still carries
// it; showing a part alone asks what that part says by itself. Each view is calibrated against
// benchmark women and men seen the same way (tools/calibrate_views.py).
const labels = (...ids) => ids.map((id) => L[id]);
export const VIEWS = [
  { id: 'face', group: 'Whole face', name: 'Face, nothing else', detail: 'hair, neck and background removed', keep: FACE_LABELS },
  { id: 'faceGray', group: 'Whole face', name: 'Face in black and white', detail: 'no colour cues, such as lipstick', keep: FACE_LABELS, gray: true },
  { id: 'faceShape', group: 'Whole face', name: 'Face shape only', detail: 'black and white, soft focus: no fine texture', keep: FACE_LABELS, gray: true, soften: 3 },
  { id: 'upper', group: 'Parts of the face', name: 'Forehead, brows and eyes', keep: labels('forehead', 'brows', 'eyes') },
  { id: 'eyes', group: 'Parts of the face', name: 'Eyes and brows', keep: labels('brows', 'eyes') },
  { id: 'mid', group: 'Parts of the face', name: 'Nose and cheeks', keep: labels('nose', 'cheeks') },
  { id: 'mouth', group: 'Parts of the face', name: 'Mouth', detail: 'lips and upper lip', keep: labels('upperLip', 'lips') },
  { id: 'jaw', group: 'Parts of the face', name: 'Chin and jawline', keep: labels('chin', 'jawline') },
  { id: 'lower', group: 'Parts of the face', name: 'Lower face', detail: 'mouth, chin and jawline', keep: labels('upperLip', 'lips', 'chin', 'jawline') },
  { id: 'hair', group: 'Around the face', name: 'Hair', detail: 'top and sides, face removed', keep: labels('hair', 'sides') },
  { id: 'neck', group: 'Around the face', name: 'Neck and shoulders', keep: labels('neck') },
  { id: 'context', group: 'Around the face', name: 'Everything except the face', keep: CONTEXT_LABELS },
];

const pick = (pts, idx) => idx.map((i) => [pts[2 * i], pts[2 * i + 1]]);

function hull(points) {
  const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function grow(poly, fx, fy = fx) {
  let cx = 0, cy = 0;
  for (const [x, y] of poly) { cx += x; cy += y; }
  cx /= poly.length; cy /= poly.length;
  return poly.map(([x, y]) => [cx + (x - cx) * fx, cy + (y - cy) * fy]);
}

function bounds(poly) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of poly) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return [x0, y0, x1, y1];
}

function inside(poly, x, y) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

// `pts`: landmarks in stage pixels. Returns a label grid at `grid` x `grid` resolution.
export function labelRegions(pts, stageSize, grid = 224) {
  const cell = stageSize / grid;
  const labels = new Uint8Array(grid * grid); // 0 = background
  const oval = pick(pts, OVAL);
  const [ox0, oy0, ox1, oy1] = bounds(oval);
  const cx = (ox0 + ox1) / 2, cy = (oy0 + oy1) / 2, hw = (ox1 - ox0) / 2, hh = (oy1 - oy0) / 2;
  const innerOval = grow(oval, 0.8);
  const meanY = (idx) => idx.reduce((s, i) => s + pts[2 * i + 1], 0) / idx.length;
  const browY = meanY(BROW_A.concat(BROW_B));
  const noseBaseY = meanY(NOSE_BASE);

  // 1. everything, by position relative to the face outline
  for (let gy = 0; gy < grid; gy++) {
    const y = (gy + 0.5) * cell, fy = (y - cy) / hh;
    for (let gx = 0; gx < grid; gx++) {
      const x = (gx + 0.5) * cell, fx = (x - cx) / hw;
      let label;
      if (fx > -1 && fx < 1 && fy > -1 && fy < 1 && inside(oval, x, y)) {
        if (y < browY) label = L.forehead;
        else if (y > noseBaseY && !inside(innerOval, x, y)) label = L.jawline;
        else label = L.cheeks;
      } else if (fy > 0.55) label = L.neck;
      else if (fx * fx + fy * fy > 2.2 * 2.2) label = L.background;
      else label = fy < -0.3 ? L.hair : L.sides;
      labels[gy * grid + gx] = label;
    }
  }

  // 2. features painted over the skin, later ones win
  const paint = (poly, label, only) => {
    const [x0, y0, x1, y1] = bounds(poly);
    const gx0 = Math.max(0, Math.floor(x0 / cell)), gx1 = Math.min(grid - 1, Math.ceil(x1 / cell));
    const gy0 = Math.max(0, Math.floor(y0 / cell)), gy1 = Math.min(grid - 1, Math.ceil(y1 / cell));
    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const i = gy * grid + gx;
        if (only && !only(labels[i])) continue;
        if (inside(poly, (gx + 0.5) * cell, (gy + 0.5) * cell)) labels[i] = label;
      }
    }
  };
  // The mesh stops mid-forehead. Stretch its top arc upward to roughly where a hairline sits
  // (the forehead is about as tall as brow-to-nose-base) and call that forehead too.
  const cap = oval.filter((p) => p[1] < browY).sort((a, b) => a[0] - b[0]).map(([x, y]) => [x, browY - (browY - y) * 2]);
  if (cap.length > 2) {
    cap.push([cap[cap.length - 1][0], browY], [cap[0][0], browY]);
    paint(cap, L.forehead, (l) => l === L.hair || l === L.sides || l === L.background);
  }
  const onFace = (l) => l >= L.forehead;
  paint(hull(pick(pts, LOWER_LIP_BOTTOM.concat(CHIN_TIP))), L.chin, onFace);
  paint(hull(pick(pts, NOSE_BASE.concat(UPPER_LIP_TOP))), L.upperLip, onFace);
  paint(hull(pick(pts, NOSE)), L.nose, onFace);
  paint(grow(hull(pick(pts, EYE_A)), 1.25, 2.0), L.eyes, onFace);
  paint(grow(hull(pick(pts, EYE_B)), 1.25, 2.0), L.eyes, onFace);
  paint(grow(hull(pick(pts, BROW_A)), 1.1, 1.5), L.brows, onFace);
  paint(grow(hull(pick(pts, BROW_B)), 1.1, 1.5), L.brows, onFace);
  paint(grow(pick(pts, LIPS), 1.12), L.lips, onFace);

  // bounding box of each region in stage px, so models whose crop misses it can be skipped
  const boxes = REGIONS.map(() => [Infinity, Infinity, -Infinity, -Infinity]);
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      const b = boxes[labels[gy * grid + gx]];
      if (gx < b[0]) b[0] = gx; if (gx > b[2]) b[2] = gx; if (gy < b[1]) b[1] = gy; if (gy > b[3]) b[3] = gy;
    }
  }
  return { labels, grid, cell, boxes: boxes.map((b) => [b[0] * cell, b[1] * cell, (b[2] + 1) * cell, (b[3] + 1) * cell]) };
}

// RGBA pixels (grid x grid): opaque white where the label matches, transparent elsewhere.
export function maskPixels(map, wanted) {
  const want = new Uint8Array(REGIONS.length);
  for (const l of [].concat(wanted)) want[l] = 1;
  const px = new Uint8ClampedArray(map.grid * map.grid * 4);
  for (let i = 0; i < map.labels.length; i++) {
    if (want[map.labels[i]]) { px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = px[4 * i + 3] = 255; }
  }
  return px;
}

// RGBA pixels marking the borders between regions (for drawing outlines).
export function borderPixels(map, rgba = [255, 255, 255, 150]) {
  const { labels, grid } = map;
  const px = new Uint8ClampedArray(grid * grid * 4);
  for (let y = 0; y < grid - 1; y++) {
    for (let x = 0; x < grid - 1; x++) {
      const i = y * grid + x;
      if (labels[i] !== labels[i + 1] || labels[i] !== labels[i + grid]) px.set(rgba, 4 * i);
    }
  }
  return px;
}

export function regionAt(map, stageX, stageY) {
  const gx = Math.floor(stageX / map.cell), gy = Math.floor(stageY / map.cell);
  if (gx < 0 || gy < 0 || gx >= map.grid || gy >= map.grid) return -1;
  return map.labels[gy * map.grid + gx];
}
