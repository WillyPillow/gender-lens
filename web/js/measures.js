// Named facial measurements and head pose, from the 478 MediaPipe landmarks.
//
// pts holds x, y, z per landmark, all in pixels of the frame (MediaPipe's z is relative depth on
// the same scale as x). Distances are taken in three dimensions, so a small head turn changes
// them less than it would change distances measured on the picture. Every measurement is a
// ratio, so the size of the face in the frame does not matter. A few more are read from the
// pixels of the aligned face (tones), using the same regions as the rest of the page.
//
// The set follows the facial-measurement literature; README.md lists the sources. Which of
// them actually separate benchmark women from men is measured, not assumed: see
// tools/fit_extras.py and the AUC shown beside each row.

const P = (pts, i) => [pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]];
const dist = (pts, i, j) => Math.hypot(pts[3 * i] - pts[3 * j], pts[3 * i + 1] - pts[3 * j + 1], pts[3 * i + 2] - pts[3 * j + 2]);
const mean = (pts, ids) => {
  const m = [0, 0, 0];
  for (const i of ids) { m[0] += pts[3 * i]; m[1] += pts[3 * i + 1]; m[2] += pts[3 * i + 2]; }
  return m.map((v) => v / ids.length);
};
const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// Landmark numbers. "A" is the side of the face on the left of the picture.
const SIDE_A = 234, SIDE_B = 454, CHIN = 152, NASION = 168, GLABELLA = 9, SUBNASALE = 2, NOSE_TIP = 1;
export const BROW_A = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55], BROW_B = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285];
const EYE_A = [33, 133, 159, 145], EYE_B = [263, 362, 386, 374];
const LIP_TOP = 0, LIP_IN_UP = 13, LIP_IN_LOW = 14, LIP_BOTTOM = 17, MOUTH_A = 61, MOUTH_B = 291;

export const MEASURES = [
  { id: 'browHeight', low: 'brow close to the eye', high: 'brow high above it', group: 'Brows and eyes', name: 'Brow-to-eye distance', detail: 'brow centre to eye centre, against the distance between the pupils' },
  { id: 'browThickness', low: 'thinner', high: 'thicker', group: 'Brows and eyes', name: 'Brow thickness', detail: 'top to bottom of the brow, against the distance between the pupils' },
  { id: 'eyeHeight', low: 'narrower', high: 'wider open', group: 'Brows and eyes', name: 'Eye opening', detail: 'lid to lid, against the distance between the pupils' },
  { id: 'eyeWidth', low: 'shorter', high: 'longer', group: 'Brows and eyes', name: 'Eye width', detail: 'corner to corner, against face width' },
  { id: 'eyeSpan', low: 'closer together', high: 'further apart', group: 'Brows and eyes', name: 'Outer-eye span', detail: 'outer corner to outer corner, against face width' },
  { id: 'eyeSpacing', low: 'closer together', high: 'further apart', group: 'Brows and eyes', name: 'Eye spacing', detail: 'distance between the pupils, against face width' },
  { id: 'noseWidth', low: 'narrower', high: 'wider', group: 'Nose and mouth', name: 'Nose width', detail: 'across the nostrils, against face width' },
  { id: 'noseLength', low: 'shorter', high: 'longer', group: 'Nose and mouth', name: 'Nose length', detail: 'bridge to base, against face height' },
  { id: 'mouthWidth', low: 'narrower', high: 'wider', group: 'Nose and mouth', name: 'Mouth width', detail: 'corner to corner, against face width' },
  { id: 'lipFullness', low: 'thinner', high: 'fuller', group: 'Nose and mouth', name: 'Lip fullness', detail: 'height of both lips, against mouth width' },
  { id: 'upperLip', low: 'shorter', high: 'longer', group: 'Nose and mouth', name: 'Upper-lip height', detail: 'nose base to lip, against face height' },
  { id: 'lowerFace', low: 'shorter', high: 'longer', group: 'Jaw and proportions', name: 'Lower-face height', detail: 'nose base to chin, as a share of bridge to chin' },
  { id: 'chinHeight', low: 'shorter', high: 'taller', group: 'Jaw and proportions', name: 'Chin height', detail: 'lower lip to chin, against face height' },
  { id: 'chinWidth', low: 'narrower', high: 'wider', group: 'Jaw and proportions', name: 'Chin width', detail: 'across the chin, against face width' },
  { id: 'jawWidth', low: 'narrower', high: 'wider', group: 'Jaw and proportions', name: 'Jaw width', detail: 'across the jaw angles, against face width' },
  { id: 'jawAtMouth', low: 'narrower', high: 'wider', group: 'Jaw and proportions', name: 'Jaw width at mouth level', detail: 'against face width' },
  { id: 'widthToLower', low: 'longer face', high: 'wider face', group: 'Jaw and proportions', name: 'Face width to lower-face height', detail: 'cheekbone width against eye level to chin' },
  { id: 'widthToHeight', low: 'longer face', high: 'wider face', group: 'Jaw and proportions', name: 'Face width to upper-face height', detail: 'cheekbone width against brow to upper lip' },
  { id: 'eyeContrast', low: 'less contrast', high: 'more contrast', group: 'Tone', name: 'Eye contrast', detail: 'how much darker the eye area is than the skin around it' },
  { id: 'browContrast', low: 'less contrast', high: 'more contrast', group: 'Tone', name: 'Brow contrast', detail: 'how much darker the brows are than the forehead' },
  { id: 'lipContrast', low: 'less contrast', high: 'more contrast', group: 'Tone', name: 'Lip contrast', detail: 'how much darker the lips are than the skin around them' },
  { id: 'lipRedness', low: 'less red', high: 'redder', group: 'Tone', name: 'Lip redness', detail: 'how much redder the lips are than the skin around them' },
  { id: 'lowerShade', low: 'lighter', high: 'darker', group: 'Tone', name: 'Lower-face shading', detail: 'how much darker the upper lip, chin and jawline are than the cheeks' },
];

export function geometry(pts) {
  const faceWidth = dist(pts, SIDE_A, SIDE_B), faceHeight = dist(pts, NASION, CHIN);
  const eyeA = mean(pts, EYE_A), eyeB = mean(pts, EYE_B), pupils = gap(P(pts, 468), P(pts, 473));
  return {
    browHeight: (gap(mean(pts, BROW_A), eyeA) + gap(mean(pts, BROW_B), eyeB)) / 2 / pupils,
    browThickness: BROW_A.slice(0, 5).reduce((t, i, k) => t + dist(pts, i, BROW_A[5 + k]) + dist(pts, BROW_B[k], BROW_B[5 + k]), 0) / 10 / pupils,
    eyeHeight: (dist(pts, 159, 145) + dist(pts, 386, 374)) / 2 / pupils,
    eyeWidth: (dist(pts, 33, 133) + dist(pts, 263, 362)) / 2 / faceWidth,
    eyeSpan: dist(pts, 33, 263) / faceWidth,
    eyeSpacing: pupils / faceWidth,
    noseWidth: dist(pts, 129, 358) / faceWidth,
    noseLength: dist(pts, NASION, SUBNASALE) / faceHeight,
    mouthWidth: dist(pts, MOUTH_A, MOUTH_B) / faceWidth,
    lipFullness: (dist(pts, LIP_TOP, LIP_IN_UP) + dist(pts, LIP_IN_LOW, LIP_BOTTOM)) / dist(pts, MOUTH_A, MOUTH_B),
    upperLip: dist(pts, SUBNASALE, LIP_TOP) / faceHeight,
    lowerFace: dist(pts, SUBNASALE, CHIN) / faceHeight,
    chinHeight: dist(pts, LIP_BOTTOM, CHIN) / faceHeight,
    chinWidth: dist(pts, 176, 400) / faceWidth,
    jawWidth: dist(pts, 58, 288) / faceWidth,
    jawAtMouth: dist(pts, 172, 397) / faceWidth,
    widthToLower: faceWidth / gap([(eyeA[0] + eyeB[0]) / 2, (eyeA[1] + eyeB[1]) / 2, (eyeA[2] + eyeB[2]) / 2], P(pts, CHIN)),
    widthToHeight: faceWidth / dist(pts, GLABELLA, LIP_TOP),
  };
}

// Head pose in degrees, from the landmarks' own depth. yaw > 0: the nose points towards the
// right of the picture as the camera recorded it. pitch > 0: the chin is raised. roll > 0: the
// head leans towards the right of the picture.
// The tracked mesh under-rotates when the head is turned far: a 60 degree turn reads as about
// 44. [raw estimate, true turn], the median over photos taken at set angles (tools/fit_yaw.py).
// Past 45 degrees the corrected angle is still only good to about 15 degrees.
const YAW_TABLE = [[0, 0], [15.2, 15], [27.3, 30], [36.4, 45], [44.0, 60], [50.8, 75], [58.9, 90]];
export function correctYaw(raw) {
  const v = Math.abs(raw), T = YAW_TABLE;
  let i = 1;
  while (i < T.length - 1 && v > T[i][0]) i++;
  const [r0, t0] = T[i - 1], [r1, t1] = T[i];
  return Math.sign(raw) * Math.min(90, t0 + ((v - r0) * (t1 - t0)) / (r1 - r0));
}
export function pose(pts) {
  const a = P(pts, SIDE_A), b = P(pts, SIDE_B), top = P(pts, 10), chin = P(pts, CHIN);
  const deg = 180 / Math.PI;
  return {
    yaw: correctYaw(Math.atan2(b[2] - a[2], b[0] - a[0]) * deg),
    pitch: Math.atan2(top[2] - chin[2], chin[1] - top[1]) * deg,
    roll: Math.atan2(b[1] - a[1], b[0] - a[0]) * deg,
  };
}

// sRGB byte -> CIELAB lightness L* and red-green a*
const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
function lab(r, g, b) {
  const R = lin(r), G = lin(g), B = lin(b);
  const x = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047, y = 0.2126 * R + 0.7152 * G + 0.0722 * B;
  return [116 * f(y) - 16, 500 * (f(x) - f(y))];
}

// Mean lightness and redness of every region of the aligned face. rgba: map.grid x map.grid
// pixels of the stage; map: labelRegions(). Returns sums and pixel counts per label number.
export function regionTones(rgba, map, labels = 13) {
  const L = new Array(labels).fill(0), a = new Array(labels).fill(0), n = new Array(labels).fill(0);
  for (let i = 0; i < map.grid * map.grid; i++) {
    const k = map.labels[i], v = lab(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]);
    L[k] += v[0];
    a[k] += v[1];
    n[k]++;
  }
  return { L, a, n };
}

// Tone measurements from regionTones(). index: region id -> label number.
export function tones(stats, index) {
  const over = (ids) => {
    let L = 0, a = 0, c = 0;
    for (const id of ids) { const k = index[id]; L += stats.L[k]; a += stats.a[k]; c += stats.n[k]; }
    return c ? { L: L / c, a: a / c } : null;
  };
  const contrast = (skin, feature) => (skin && feature ? (skin.L - feature.L) / (skin.L + feature.L) : null);
  const upperSkin = over(['forehead', 'cheeks', 'nose']), lowerSkin = over(['cheeks', 'chin', 'upperLip']);
  const lips = over(['lips']);
  return {
    eyeContrast: contrast(upperSkin, over(['eyes'])),
    browContrast: contrast(over(['forehead']), over(['brows'])),
    lipContrast: contrast(lowerSkin, lips),
    lipRedness: lips && lowerSkin ? lips.a - lowerSkin.a : null,
    lowerShade: contrast(over(['cheeks']), over(['upperLip', 'chin', 'jawline'])),
  };
}
