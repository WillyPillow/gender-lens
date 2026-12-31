// Chart pieces for the named measurements, the named concepts, the human-rated scale, the glance
// test and the head-turn sweep. Plain DOM and SVG; colours come from the CSS tokens.

import { el, tip, pct, signed, createStrip } from './charts.js';
import { shareBelow } from './geometry.js';
import { T, N } from './i18n.js';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
// One node, or a list: the first takes the keyboard's focus, the others (its cells) the pointer.
const hoverTip = (nodes, lines) => {
  const [node, ...cells] = [].concat(nodes).filter(Boolean);
  const show = (e) => {
    const l = lines();
    if (!l) return;
    const r = node.getBoundingClientRect();
    tip.show(l, e.clientX ?? r.left + r.width / 2, e.clientY ?? r.bottom);
  };
  for (const cell of cells.length ? cells : [node]) {
    cell.addEventListener('pointermove', show);
    cell.addEventListener('pointerleave', () => tip.hide());
  }
  node.addEventListener('focus', show);
  node.addEventListener('blur', () => tip.hide());
};

// ---- ranked rows -----------------------------------------------------------------------
// One row per named quantity: where the frame sits on the two curves of benchmark women and of
// benchmark men, drawn as in the part-by-part rows. Every strip is turned so that the side where
// benchmark women sit is on the right, as everywhere else on the page; the words at its ends say
// what that side means.
//
// items: [{ key, group, name, detail, low, high }]; refs[key]: { female[101], male[101], auc,
// womenHigher, lo, hi, retest: [median, p90], mirror: [median, p90] } from models/extras.json.
export function createRankRows(host, items, refs, { format = (v) => v.toFixed(2), minAuc = 0.6, extra, pull } = {}) {
  host.replaceChildren();
  const rows = new Map();
  let group = null, values = {}, compare = null;
  for (const item of items) {
    const ref = refs[item.key];
    if (!ref) continue;
    if (item.group && item.group !== group) { group = item.group; el('div', { class: 'group-label', text: () => T(item.group) }, host); }
    const row = el('div', { class: 'rrow pending' + (ref.auc < minAuc ? ' weak' : ''), tabindex: '0' }, host);
    const name = el('div', { class: 'name', text: () => T(item.name) }, row);
    if (item.tag) el('span', { class: 'tag', text: () => T(item.tag) }, name);
    if (item.detail) el('small', { text: () => T.of(item.key, item.detail) }, name);
    const strip = el('div', { class: 'rstrip' }, row);
    const ends = el('div', { class: 'ends', 'aria-hidden': 'true' }, strip);
    el('span', { text: () => T.of(item.key, ref.womenHigher ? item.low : item.high) }, ends);
    el('span', { text: () => T.of(item.key, ref.womenHigher ? item.high : item.low) }, ends);
    // fewer, smoother slices than the score strips: these come from a few hundred faces each
    const curves = createStrip(el('div', { class: 'strip' }, strip), ref, {
      labels: false, compact: true, domain: [ref.lo, ref.hi], flip: !ref.womenHigher, ticks: [], bins: 36, smooth: 3,
      title: (v) => `${T(item.name)} · ${format(v)}`,
    });
    const val = el('div', { class: 'val', text: '·' }, row);
    const shareF = el('div', { class: 'share f' }, row), shareM = el('div', { class: 'share m' }, row);
    const pullCell = pull ? el('div', { class: 'pull' }, row) : null;
    const pullBar = pullCell ? el('i', {}, pullCell) : null;
    el('div', { class: 'auc', text: ref.auc.toFixed(2) }, row);
    rows.set(item.key, { row, curves, val, shareF, shareM, pullBar, ref, item });
    // the curves answer for the point under the pointer; the rest of the row gives the row's figures
    hoverTip([row, name, ends, val, shareF, shareM, pullCell, row.lastChild], () => {
      const v = values[item.key], lines = [{ title: T(item.name) }];
      if (item.detail) lines.push({ dim: T.of(item.key, item.detail) });
      if (v == null) lines.push({ dim: T('Explain a frame to measure this') });
      else lines.push({ label: T('This frame'), value: format(v) }, { label: T('Benchmark women below this'), value: pct(shareBelow(ref.female, v)) }, { label: T('Benchmark men below this'), value: pct(shareBelow(ref.male, v)) });
      if (compare && compare[item.key] != null) lines.push({ label: T('Frame A'), value: format(compare[item.key]) });
      // short labels, short values: every line fits the tooltip without wrapping
      lines.push({ label: T('Median woman · man'), value: `${format(ref.female[50])} · ${format(ref.male[50])}` });
      lines.push({ label: T('Separates women from men'), value: `AUC ${ref.auc.toFixed(2)}${ref.auc < minAuc ? T(', weak') : ''}` });
      const size = (v) => format(v).replace(/^[+−]/, '');
      if (ref.retest) lines.push({ label: T('Re-capture noise, typical · 1 in 10'), value: `${size(ref.retest[0])} · ${size(ref.retest[1])}` });
      if (ref.mirror) lines.push({ label: T('Mirror-image noise, typical · 1 in 10'), value: `${size(ref.mirror[0])} · ${size(ref.mirror[1])}` });
      if (extra) lines.push(...extra(item.key, v));
      return lines;
    });
  }
  const paint = () => {
    for (const [key, r] of rows) {
      const v = values[key], a = compare && compare[key];
      r.row.classList.toggle('pending', v == null);
      r.curves.set(v == null ? null : v);
      r.curves.setCompare(a == null ? null : a);
      if (v == null) { r.val.textContent = '·'; r.shareF.textContent = r.shareM.textContent = ''; if (r.pullBar) r.pullBar.style.width = '0'; continue; }
      r.val.textContent = format(v);
      r.shareF.textContent = pct(shareBelow(r.ref.female, v));
      r.shareM.textContent = pct(shareBelow(r.ref.male, v));
      if (r.pullBar) {
        const p = pull(key, v);
        r.pullBar.className = p >= 0 ? 'pos' : 'neg';
        r.pullBar.style.width = clamp(Math.abs(p) / 1.5, 0, 1) * 50 + '%';
        r.pullBar.parentNode.title = p >= 0 ? T`${signed(p, 2)} log-odds towards female` : T`${signed(p, 2)} log-odds towards male`;
      }
    }
  };
  return {
    update(next, nextCompare = null) { values = next || {}; compare = nextCompare; paint(); },
  };
}

// ---- one measurement moved, each way ------------------------------------------------------
// One row per measurement, two thin bars on one axis: how far the read moves when the
// measurement is made smaller (upper bar) and larger (lower bar). The words beside the
// figures say which is which, in the measurement's own terms ("narrower", "wider").
// items: [{ key, group, name, low, high }]. update(values, max, marks): values[key] =
// { low, high } in points, either null until it is known; marks[key] = the same for the
// average benchmark face, drawn as a tick on each bar's line.
export function createWarpRows(host, items, { onPick, describe }) {
  host.replaceChildren();
  const rows = new Map();
  let group = null;
  for (const item of items) {
    if (item.group && item.group !== group) { group = item.group; el('div', { class: 'group-label', text: () => T(item.group) }, host); }
    const row = el('div', { class: 'row pending', tabindex: '0', role: 'button' }, host);
    el('div', { class: 'name', text: () => T(item.name) }, row);
    const track = el('div', { class: 'track' }, row);
    const bars = { low: el('div', { class: 'bar low pos', style: 'width:0' }, track), high: el('div', { class: 'bar high pos', style: 'width:0' }, track) };
    const ticks = { low: el('i', { class: 'mark low', hidden: '' }, track), high: el('i', { class: 'mark high', hidden: '' }, track) };
    const val = el('div', { class: 'val' }, row), figures = {};
    for (const end of ['low', 'high']) {
      el('span', { text: () => T.of(item.key, item[end]) }, val);
      figures[end] = el('b', { text: '·' }, val);
    }
    rows.set(item.key, { row, bars, ticks, figures });
    hoverTip([row], () => describe(item.key));
    row.addEventListener('click', () => onPick(item.key));
    row.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPick(item.key); } });
  }
  return {
    update(values, max, marks) {
      for (const [key, r] of rows) {
        const v = values[key] || {}, m = (marks && marks[key]) || {};
        r.row.classList.toggle('pending', v.low == null && v.high == null);
        for (const end of ['low', 'high']) {
          const d = v[end];
          r.ticks[end].hidden = m[end] == null || d == null;
          if (m[end] != null) r.ticks[end].style.left = 50 + clamp((m[end] / max) * 50, -50, 50) + '%';
          r.bars[end].className = `bar ${end} ${d == null || d >= 0 ? 'pos' : 'neg'}`;
          r.bars[end].style.width = d == null ? '0' : Math.min(50, (Math.abs(d) / max) * 50) + '%';
          r.figures[end].textContent = d == null ? '·' : signed(d);
        }
      }
    },
    highlight(key) { for (const [k, r] of rows) r.row.classList.toggle('hot', k === key); },
  };
}

// ---- line charts (shared frame) ---------------------------------------------------------
const W = 640, H = 250, PAD = { l: 46, r: 14, t: 14, b: 46 };
const SCORE = [-200, 200];
const yOf = (s) => PAD.t + (1 - (clamp(s, SCORE[0], SCORE[1]) - SCORE[0]) / (SCORE[1] - SCORE[0])) * (H - PAD.t - PAD.b);
function frameSvg(host, label, medians = false, extra = 0) {
  host.replaceChildren();
  const svg = el('svg', { viewBox: `0 0 ${W} ${H + extra}`, class: 'chart', role: 'img', 'aria-label': () => T(label) }, host);
  for (const s of [-200, -100, 0, 100, 200]) {
    el('line', { x1: PAD.l, x2: W - PAD.r, y1: yOf(s), y2: yOf(s), class: s === 0 ? 'zero' : 'grid' }, svg);
    el('text', { x: PAD.l - 8, y: yOf(s) + 4, class: 'tick end', text: signed(s) }, svg);
  }
  if (medians) {
    el('text', { x: W - PAD.r - 4, y: yOf(100) - 5, class: 'tick end', text: () => T('median benchmark woman') }, svg);
    el('text', { x: W - PAD.r - 4, y: yOf(-100) + 13, class: 'tick end', text: () => T('median benchmark man') }, svg);
  }
  return svg;
}
const path = (pts) => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');

// ---- glance test ------------------------------------------------------------------------
// ref: extras.glance; metres: nominal viewing distance = metres / face width in pixels.
export function createGlanceChart(host, ref, metres) {
  const cols = ['full', ...ref.sizes.map(String)];
  const svg = frameSvg(host, N('Score as the face gets smaller'));
  const xOf = (i) => PAD.l + 22 + (i * (W - PAD.l - PAD.r - 44)) / (cols.length - 1);
  // bands and medians of benchmark women and men: drawn for the read on show, when it has them
  const groups = [['female', 'f'], ['male', 'm']].map(([g, cls]) => ({ g, band: el('path', { class: 'band ' + cls, d: '' }, svg), median: el('path', { class: 'median ' + cls, d: '' }, svg) }));
  cols.forEach((c, i) => {
    el('text', { x: xOf(i), y: H - PAD.b + 16, class: 'tick mid', text: c === 'full' ? () => T('as recorded') : c + ' px' }, svg);
    el('text', { x: xOf(i), y: H - PAD.b + 31, class: 'tick mid dim', text: c === 'full' ? () => T('close up') : '≈ ' + Math.round(metres / c) + ' m' }, svg);
  });
  const line = el('path', { class: 'frame-line', d: '' }, svg), dots = el('g', {}, svg);
  let scores = {}, by = ref.bySize, name = '';
  cols.forEach((c, i) => {
    const hit = el('rect', { x: xOf(i) - 30, y: PAD.t, width: 60, height: H - PAD.t - PAD.b, class: 'hit', tabindex: '0', role: 'img',
      'aria-label': () => (c === 'full' ? T('As recorded') : T`Face ${c} pixels wide, about ${Math.round(metres / c)} m away`) }, svg);
    hoverTip(hit, () => {
      const b = by && by[c];
      return [
        { title: c === 'full' ? T('As recorded') : T`Face ${c} pixels wide, about ${Math.round(metres / c)} m away` },
        scores[c] == null ? { dim: T('Explain a frame to measure this') } : { label: T`This frame · ${name}`, value: signed(scores[c]) },
        ...(b ? [
          { label: T('Median benchmark woman · man'), value: `${signed(b.female[2])} · ${signed(b.male[2])}` },
          { label: T('Middle 80% of women'), value: T`${signed(b.female[0])} to ${signed(b.female[4])}` },
          { label: T('Middle 80% of men'), value: T`${signed(b.male[0])} to ${signed(b.male[4])}` },
          { label: T('Benchmark faces read correctly'), value: `${pct(b.correct)} · AUC ${b.auc.toFixed(2)}` },
        ] : [{ dim: T('No benchmark bands for this read') }]),
      ];
    });
  });
  return {
    // next: { size: score } for the read on show; bySize: that read's benchmark bands, or null; label: its name
    update(next, bySize = ref.bySize, label = T('Averaged')) {
      scores = next || {};
      by = bySize;
      name = label;
      for (const { g, band, median } of groups) {
        const top = by ? cols.map((c, i) => [xOf(i), yOf(by[c][g][4])]) : [], bottom = by ? cols.map((c, i) => [xOf(i), yOf(by[c][g][0])]).reverse() : [];
        band.setAttribute('d', by ? path(top.concat(bottom)) + 'Z' : '');
        median.setAttribute('d', by ? path(cols.map((c, i) => [xOf(i), yOf(by[c][g][2])])) : '');
      }
      const pts = cols.map((c, i) => (scores[c] == null ? null : [xOf(i), yOf(scores[c])])).filter(Boolean);
      line.setAttribute('d', pts.length > 1 ? path(pts) : '');
      dots.replaceChildren();
      for (const p of pts) el('circle', { cx: p[0], cy: p[1], r: 4.5, class: 'frame-dot' }, dots);
    },
  };
}

// ---- head-turn sweep --------------------------------------------------------------------
// samples: [{ turn, bin, score, thumb }]: turn in degrees, negative = towards the left of the
// mirrored preview; score is null until the captured frame has been scored; thumb is a small
// canvas of the aligned picture the models were given.
export const SWEEP_BIN = 15, SWEEP_MAX = 90, SWEEP_KEEP = 3; // 15 degrees: the angle is not known more finely than that
const SWEEP_EDGE = SWEEP_MAX + SWEEP_BIN / 2;
export const sweepBinOf = (turn) => Math.round(clamp(turn, -SWEEP_MAX, SWEEP_MAX) / SWEEP_BIN);
export const SWEEP_BINS = 2 * (SWEEP_MAX / SWEEP_BIN) + 1;
export function sweepBins(samples) {
  const bins = new Map();
  for (const s of samples) {
    if (!bins.has(s.bin)) bins.set(s.bin, []);
    bins.get(s.bin).push(s);
  }
  return [...bins].map(([k, all]) => {
    const v = all.filter((s) => s.score != null).sort((a, b) => a.score - b.score);
    const mid = v.length ? v[(v.length - 1) >> 1] : null;
    return {
      k, turn: k * SWEEP_BIN, captured: all.length, n: v.length,
      median: v.length ? (v.length % 2 ? mid.score : (mid.score + v[v.length >> 1].score) / 2) : null,
      low: v.length ? v[0].score : null, high: v.length ? v[v.length - 1].score : null,
      shown: mid || all[0],
    };
  }).sort((a, b) => a.k - b.k);
}
const sideOf = (t) => (Math.abs(t) < SWEEP_BIN / 2 ? T('facing the camera') : t < 0 ? T`${Math.abs(Math.round(t))}° left` : T`${Math.abs(Math.round(t))}° right`);

// ref: optional { trusted } = the head turn up to which the benchmark has enough faces.
export function createSweepChart(host, ref = {}) {
  const ROW = 22; // room under the plot for the slots that show what has been captured
  const svg = frameSvg(host, N('Averaged score against head turn'), false, ROW);
  const x0 = PAD.l, x1 = W - PAD.r, bottom = H - PAD.b;
  const xOf = (t) => x0 + ((clamp(t, -SWEEP_EDGE, SWEEP_EDGE) + SWEEP_EDGE) / (2 * SWEEP_EDGE)) * (x1 - x0);
  if (ref.trusted && ref.trusted < SWEEP_MAX) {
    for (const [a, b] of [[-SWEEP_EDGE, -ref.trusted], [ref.trusted, SWEEP_EDGE]]) el('rect', { x: xOf(a), y: PAD.t, width: xOf(b) - xOf(a), height: bottom - PAD.t, class: 'unsure' }, svg);
    el('text', { x: xOf(ref.trusted) + 5, y: bottom - 6, class: 'tick dim', text: () => T`few benchmark faces past ${ref.trusted}°` }, svg);
  }
  for (const t of [-90, -60, -30, 0, 30, 60, 90]) {
    el('line', { x1: xOf(t), x2: xOf(t), y1: PAD.t, y2: bottom, class: t === 0 ? 'zero' : 'grid' }, svg);
    el('text', { x: xOf(t), y: bottom + ROW + 16, class: 'tick mid', text: Math.abs(t) + '°' }, svg);
  }
  el('text', { x: x0, y: bottom + ROW + 33, class: 'tick dim', text: () => T('← turned towards the left of the preview') }, svg);
  el('text', { x: xOf(0), y: bottom + ROW + 33, class: 'tick mid dim', text: () => T('facing the camera') }, svg);
  el('text', { x: x1, y: bottom + ROW + 33, class: 'tick end dim', text: () => T('towards the right →') }, svg);

  // three slots per angle: empty, captured, scored
  const slots = new Map(), half = SWEEP_MAX / SWEEP_BIN, cell = xOf(SWEEP_BIN) - xOf(0), pip = Math.min(7, (cell - 6) / SWEEP_KEEP);
  for (let k = -half; k <= half; k++) {
    const cx = xOf(k * SWEEP_BIN), row = [];
    for (let j = 0; j < SWEEP_KEEP; j++) row.push(el('rect', { x: cx + (j - SWEEP_KEEP / 2) * (pip + 2) + 1, y: bottom + 8, width: pip, height: pip, rx: 2, class: 'slot' }, svg));
    slots.set(k, row);
  }
  const ranges = el('g', {}, svg), dots = el('g', {}, svg), line = el('path', { class: 'frame-line', d: '' }, svg), marks = el('g', {}, svg);
  const pointer = el('g', { class: 'pointer' }, svg);
  el('line', { x1: 0, x2: 0, y1: PAD.t, y2: bottom + 6 }, pointer);
  el('path', { d: 'M-5 0 L5 0 L0 7 Z', transform: `translate(0 ${PAD.t - 8})` }, pointer);
  const pointerText = el('text', { x: 8, y: PAD.t + 3, class: 'tick', text: '' }, pointer);
  pointer.setAttribute('visibility', 'hidden');

  let bins = [], shownBin = null;
  const hit = el('rect', { x: x0, y: PAD.t, width: x1 - x0, height: bottom + ROW - PAD.t, class: 'hit' }, svg);
  const describe = (e) => {
    if (!bins.length) return;
    const r = svg.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * W;
    const b = bins.reduce((best, c) => (Math.abs(xOf(c.turn) - x) < Math.abs(xOf(best.turn) - x) ? c : best));
    shownBin = b.k;
    const lines = [{ title: b.k === 0 ? T('Facing the camera') : T`Turned about ${sideOf(b.turn)} in the preview` }];
    if (b.shown && b.shown.thumb) lines.push({ picture: b.shown.thumb });
    if (b.n) {
      lines.push({ label: b.n > 1 ? T('Median averaged score') : T('Averaged score'), value: signed(b.median) });
      if (b.n > 1) lines.push({ label: T('Lowest to highest'), value: T`${signed(b.low)} to ${signed(b.high)}` });
    }
    lines.push({ label: T('Frames scored / captured'), value: `${b.n} / ${b.captured}` });
    if (b.shown && b.shown.thumb) lines.push({ dim: T('The picture is what the models were given.') });
    tip.show(lines, e.clientX, e.clientY);
  };
  hit.addEventListener('pointermove', describe);
  hit.addEventListener('pointerdown', describe);
  hit.addEventListener('pointerleave', () => { shownBin = null; tip.hide(); });
  return {
    update(samples) {
      bins = sweepBins(samples);
      if (!bins.length && shownBin != null) { shownBin = null; tip.hide(); }
      const byK = new Map(bins.map((b) => [b.k, b]));
      for (const [k, row] of slots) {
        const b = byK.get(k);
        row.forEach((r, j) => r.setAttribute('class', 'slot' + (b && j < b.n ? ' scored' : b && j < b.captured ? ' captured' : '')));
      }
      dots.replaceChildren(); ranges.replaceChildren(); marks.replaceChildren();
      for (const s of samples) if (s.score != null) el('circle', { cx: xOf(s.turn), cy: yOf(s.score), r: 2.5, class: 'sample' }, dots);
      const have = bins.filter((b) => b.n);
      // one stroke per run of neighbouring angles, so an angle that was skipped shows as a gap
      let d = '';
      have.forEach((b, i) => { d += (i && have[i - 1].k === b.k - 1 ? 'L' : 'M') + xOf(b.turn).toFixed(1) + ' ' + yOf(b.median).toFixed(1); });
      line.setAttribute('d', d);
      for (const b of have) {
        if (b.n > 1) el('line', { x1: xOf(b.turn), x2: xOf(b.turn), y1: yOf(b.low), y2: yOf(b.high), class: 'range' }, ranges);
        el('circle', { cx: xOf(b.turn), cy: yOf(b.median), r: 4.5, class: 'frame-dot' }, marks);
      }
    },
    // where the head is now (null: no face)
    point(turn) {
      if (turn == null) { pointer.setAttribute('visibility', 'hidden'); return; }
      const x = xOf(turn), right = x > x1 - 70;
      pointer.setAttribute('visibility', 'visible');
      pointer.setAttribute('transform', `translate(${x.toFixed(1)} 0)`);
      pointerText.textContent = Math.abs(turn) < 2.5 ? '0°' : turn < 0 ? T`${Math.round(Math.abs(turn))}° left` : T`${Math.round(Math.abs(turn))}° right`;
      pointerText.setAttribute('x', right ? -8 : 8);
      pointerText.setAttribute('class', right ? 'tick end' : 'tick');
    },
  };
}
