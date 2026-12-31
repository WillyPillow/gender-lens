// Chart pieces: distribution strips, the score trace, diverging bar rows, the face map and
// the class-activation panels. Plain DOM, SVG and canvas; colours come from the CSS tokens.

import { shareBelow, invert, apply } from './geometry.js';
import { REGIONS, borderPixels, regionAt } from './regions.js';
import { T, say, sayAttr, onLanguage } from './i18n.js';

const SVG = 'http://www.w3.org/2000/svg';
// `text`, or any attribute, may be a function: it then follows the language (i18n.js).
export const el = (tag, attrs = {}, parent) => {
  const node = tag === 'svg' || parent instanceof SVGElement ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') say(node, v);
    else if (k === 'class') node.setAttribute('class', v);
    else sayAttr(node, k, v);
  }
  if (parent) parent.appendChild(node);
  return node;
};
// Rounds the size, then puts the sign: the two directions round alike, and nothing prints as "−0".
export const signed = (v, digits = 0) => { const t = Math.abs(v).toFixed(digits); return (Number(t) === 0 ? '' : v > 0 ? '+' : '−') + t; };
export const pct = (f) => (f < 0.005 ? '<1%' : f > 0.995 ? '>99%' : Math.round(f * 100) + '%');

// ---- theme tokens, readable from canvas code -------------------------------------------
let tokens = null;
const hexToRgb = (hex) => {
  const h = hex.trim().replace('#', '');
  const n = parseInt(h.length === 3 ? h.replace(/./g, '$&$&') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
export function theme() {
  if (!tokens) {
    const cs = getComputedStyle(document.documentElement);
    const get = (name) => cs.getPropertyValue(name).trim();
    tokens = {};
    for (const k of ['bg', 'surface', 'surface-2', 'ink', 'ink-2', 'line', 'axis', 'female', 'male', 'neutral']) {
      tokens[k] = get('--' + k);
      tokens[k + 'Rgb'] = hexToRgb(tokens[k]);
    }
  }
  return tokens;
}
export function onThemeChange(fn) {
  const reset = () => { tokens = null; fn(); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', reset);
  new MutationObserver(reset).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}
// ---- sentences with their results marked ---------------------------------------------------
// Explanations and results share sentences. Wrap each value computed from the reader's own
// frame in hi() while building the string and write it with rich(): the values are set in
// bold, so a reader who knows the page can pick them out without reading the explanation.
const HI = ['\uE000', '\uE001'];
export const hi = (value) => HI[0] + value + HI[1];
export const plain = (text) => text.split(HI[0]).join('').split(HI[1]).join('');
// `text` may be a function: it is then run again when the language changes, as long as the
// host still shows what it wrote.
export function rich(host, text) {
  if (typeof text === 'function') {
    const write = text;
    text = write();
    host.relabel = () => { if (host.richText === text && host.textContent === plain(text)) rich(host, write); };
  } else host.relabel = null;
  if (host.textContent === plain(text) && host.richText === text) return; // unchanged: leave the nodes alone
  host.richText = text;
  host.replaceChildren();
  for (const part of text.split(new RegExp(`(${HI[0]}[^${HI[1]}]*${HI[1]})`))) {
    if (!part) continue;
    if (part[0] === HI[0]) el('b', { class: 'v', text: part.slice(1, -1) }, host);
    else host.append(part);
  }
}

const rgba = (rgb, a) => `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;

// ---- tooltip ---------------------------------------------------------------------------
const tipEl = () => document.getElementById('tooltip');
export const tip = {
  // lines: [{ title }, { value, label }, { dim }, { picture: a canvas, drawn into the tooltip }]
  show(lines, x, y) {
    const t = tipEl();
    t.replaceChildren();
    for (const line of lines) {
      if (line.title) el('div', { class: 't-title', text: line.title }, t);
      else if (line.dim) el('div', { class: 't-dim', text: line.dim }, t);
      else if (line.picture) {
        const c = document.createElement('canvas');
        c.width = line.picture.width; c.height = line.picture.height; c.className = 't-picture';
        c.getContext('2d').drawImage(line.picture, 0, 0);
        t.appendChild(c);
      }
      else {
        const row = el('div', { class: 't-row' }, t);
        el('span', { text: line.label }, row);
        el('b', { text: line.value }, row);
      }
    }
    t.hidden = false;
    // measured at the corner: where it last sat must not squeeze it
    t.style.left = t.style.top = '0px';
    const r = t.getBoundingClientRect();
    const left = Math.max(8, Math.min(window.innerWidth - r.width - 8, x + 14));
    const top = y + 18 + r.height > window.innerHeight ? y - r.height - 12 : y + 18;
    t.style.left = left + 'px';
    t.style.top = Math.max(8, top) + 'px';
  },
  hide() { tipEl().hidden = true; },
};

// ---- magnifier -------------------------------------------------------------------------
// One enlarged picture for the whole page. Hovering a thumbnail shows it beside the thumbnail;
// a click or tap keeps it open until the next click, a click elsewhere, or Escape.
const zoom = (() => {
  let box, canvas, caption, hint, anchor = null, pinned = false, source = null, detail = '';
  function place() {
    if (!anchor) return;
    const a = anchor.getBoundingClientRect(), vw = document.documentElement.clientWidth, vh = window.innerHeight;
    const side = Math.round(Math.max(140, Math.min(420, vw - 34, vh - 120)));
    canvas.style.width = canvas.style.height = caption.style.maxWidth = hint.style.maxWidth = side + 'px';
    const b = box.getBoundingClientRect();
    let left = a.right + 12, top = a.top + a.height / 2 - b.height / 2;
    if (left + b.width > vw - 8) { // no room beside the thumbnail: below it, or above
      left = Math.max(8, Math.min(vw - b.width - 8, a.left));
      top = a.bottom + 8 + b.height <= vh - 8 ? a.bottom + 8 : a.top - b.height - 8;
    }
    box.style.left = Math.round(left) + 'px';
    box.style.top = Math.round(Math.max(8, Math.min(vh - b.height - 8, top))) + 'px';
  }
  function draw() {
    canvas.width = source.width;
    canvas.height = source.height;
    canvas.getContext('2d').drawImage(source, 0, 0);
  }
  function close() {
    if (!anchor) return;
    anchor.setAttribute('aria-expanded', 'false');
    anchor = null;
    pinned = false;
    box.hidden = true;
  }
  function build() {
    box = el('div', { class: 'zoom', hidden: '' }, document.body);
    canvas = el('canvas', { role: 'img' }, box);
    caption = el('p', { class: 'zoom-caption' }, box);
    hint = el('p', { class: 'zoom-hint' }, box);
    box.addEventListener('click', close);
    document.addEventListener('pointerdown', (e) => { if (pinned && !box.contains(e.target) && !anchor.contains(e.target)) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && anchor) close(); });
    addEventListener('scroll', place, { passive: true, capture: true });
    addEventListener('resize', place);
  }
  function show(button, picture, name, more, keep) {
    if (!box) build();
    if (anchor && anchor !== button) close();
    anchor = button;
    source = picture;
    detail = more || '';
    pinned = keep;
    button.setAttribute('aria-expanded', keep ? 'true' : 'false');
    box.classList.toggle('pinned', keep);
    canvas.setAttribute('aria-label', T`What the models were shown: ${name}`);
    caption.textContent = name;
    hint.textContent = (detail ? T`${detail.charAt(0).toUpperCase() + detail.slice(1)}. ` : '') + (keep ? T('Click or tap to close.') : T('Click to keep this open.'));
    draw();
    box.hidden = false;
    place();
  }
  // its words are written when it opens: on a change of language it closes, and keeps none
  onLanguage(() => { if (box) { close(); caption.textContent = hint.textContent = ''; canvas.removeAttribute('aria-label'); } });
  return {
    hover(button, picture, name, more) { if (!(pinned && anchor)) show(button, picture, name, more, false); },
    leave(button) { if (anchor === button && !pinned) close(); },
    toggle(button, picture, name, more) { if (pinned && anchor === button) close(); else show(button, picture, name, more, true); },
    refresh(button) { if (anchor === button) draw(); },
    drop(button) { if (anchor === button) close(); },
  };
})();

// ---- distribution strip ----------------------------------------------------------------
// Two reference densities (benchmark men and women) on one axis, with a marker. The default
// axis is the read score; the part-by-part rows pass a log-odds axis instead, and the rows of
// measurements and concepts pass each quantity's own range, turned (flip) where benchmark women
// have the lower values, so that their side is on the right there too. ref.female and ref.male
// are percentiles, so a curve is how much of each group falls in each of `bins` slices, smoothed.
const SCORE_DOMAIN = [-250, 250];
export function createStrip(host, ref, { labels = true, domain = SCORE_DOMAIN, ticks = [-100, 0, 100], compact = false, title, flip = false, bins = 50, smooth = 2, crowd = null } = {}) {
  // crowd: the name of the faces the curves are of, where they are not the benchmark's
  const DOMAIN = domain;
  const W = 600, H = compact ? 46 : 70, base = compact ? 38 : 58, top = compact ? 6 : 12;
  const X = (s) => { const t = (Math.max(DOMAIN[0], Math.min(DOMAIN[1], s)) - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0]); return (flip ? 1 - t : t) * W; };
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': () => (crowd ? T`Where ${crowd} men and women score, with your score marked` : T('Where benchmark men and women score, with your score marked')) });
  host.replaceChildren(svg);

  const step = (DOMAIN[1] - DOMAIN[0]) / bins;
  const density = (q) => {
    let d = [];
    for (let i = 0; i < bins; i++) d.push(shareBelow(q, DOMAIN[0] + (i + 1) * step) - shareBelow(q, DOMAIN[0] + i * step));
    for (let pass = 0; pass < smooth; pass++) d = d.map((v, i) => ((d[i - 1] || 0) + 2 * v + (d[i + 1] || 0)) / 4);
    return d;
  };
  const dm = density(ref.male), df = density(ref.female);
  const peak = Math.max(...dm, ...df);
  const path = (d, close) => {
    const pts = d.map((v, i) => [X(DOMAIN[0] + (i + 0.5) * step), base - (v / peak) * (base - top)]);
    if (flip) pts.reverse(); // left to right on the page
    const line = 'M' + pts.map((p) => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('L');
    return close ? `M0 ${base}L${line.slice(1)}L${W} ${base}Z` : line;
  };
  for (const [d, cls] of [[dm, 'm'], [df, 'f']]) {
    el('path', { d: path(d, true), class: 'area ' + cls }, svg);
    el('path', { d: path(d, false), class: 'curve ' + cls }, svg);
  }
  el('line', { x1: 0, x2: W, y1: base, y2: base, class: 'base' }, svg);
  for (const s of ticks) el('line', { x1: X(s), x2: X(s), y1: base, y2: base + 5, class: 'tick' }, svg);
  const cross = el('line', { y1: top - 2, y2: base, class: 'cross', visibility: 'hidden' }, svg);
  // an earlier value to compare with (frame A), drawn under the current one
  const then = el('g', { class: 'you then', visibility: 'hidden' }, svg);
  const thenNeedle = el('line', { y1: top + 6, y2: base }, then), thenDot = el('circle', { cy: base, r: compact ? 6 : 5 }, then);
  const you = el('g', { class: 'you', visibility: 'hidden' }, svg);
  const range = el('line', { y1: base, y2: base, class: 'range' }, you);
  const needle = el('line', { y1: top - 4, y2: base }, you);
  const dot = el('circle', { cy: base, r: compact ? 6 : 5 }, you);
  if (labels) { // after the marker, with a halo in the page colour: the marker's line passes behind a name, not through it
    el('text', { x: X(DOMAIN[0] + (dm.indexOf(Math.max(...dm)) + 0.5) * step), y: 9, 'text-anchor': 'middle', class: 'lbl', text: () => T('benchmark men') }, svg);
    el('text', { x: X(DOMAIN[0] + (df.indexOf(Math.max(...df)) + 0.5) * step), y: 9, 'text-anchor': 'middle', class: 'lbl', text: () => T('benchmark women') }, svg);
  }

  svg.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect();
    const f = (e.clientX - r.left) / r.width;
    const s = DOMAIN[0] + (flip ? 1 - f : f) * (DOMAIN[1] - DOMAIN[0]);
    cross.setAttribute('x1', X(s));
    cross.setAttribute('x2', X(s));
    cross.setAttribute('visibility', 'visible');
    tip.show([
      { title: title ? title(s) : T`Score ${signed(s)}` },
      { label: crowd ? T`${crowd} women below this` : T('benchmark women below this'), value: pct(shareBelow(ref.female, s)) },
      { label: crowd ? T`${crowd} men below this` : T('benchmark men below this'), value: pct(shareBelow(ref.male, s)) },
    ], e.clientX, e.clientY);
  });
  svg.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hide(); });

  return {
    set(score, lo, hi) {
      if (score == null) { you.setAttribute('visibility', 'hidden'); return; }
      you.setAttribute('visibility', 'visible');
      needle.setAttribute('x1', X(score));
      needle.setAttribute('x2', X(score));
      dot.setAttribute('cx', X(score));
      range.setAttribute('x1', X(lo ?? score));
      range.setAttribute('x2', X(hi ?? score));
    },
    setCompare(score) {
      then.setAttribute('visibility', score == null ? 'hidden' : 'visible');
      if (score == null) return;
      for (const [node, attrs] of [[thenNeedle, ['x1', 'x2']], [thenDot, ['cx']]]) for (const a of attrs) node.setAttribute(a, X(score));
    },
  };
}

// ---- 60-second trace -------------------------------------------------------------------
export function createTimeline(canvas, windowMs = 60000) {
  const pts = []; // [time, score]
  function draw() {
    const t = theme(), dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const c = canvas.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const now = pts.length ? pts[pts.length - 1][0] : 0;
    const padR = 86, plotW = w - padR;
    let ext = 150;
    for (const [, s] of pts) ext = Math.max(ext, Math.min(250, Math.abs(s) + 20));
    const Y = (s) => h / 2 - (Math.max(-ext, Math.min(ext, s)) / ext) * (h / 2 - 6);
    const Xt = (time) => plotW - ((now - time) / windowMs) * plotW;
    c.fillStyle = rgba(t.femaleRgb, 0.07);
    c.fillRect(0, 0, plotW, h / 2);
    c.fillStyle = rgba(t.maleRgb, 0.07);
    c.fillRect(0, h / 2, plotW, h / 2);
    c.strokeStyle = t.axis;
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, h / 2 + 0.5); c.lineTo(plotW, h / 2 + 0.5); c.stroke();
    c.font = '11px ' + getComputedStyle(document.body).fontFamily;
    c.fillStyle = t['ink-2'];
    c.textBaseline = 'middle';
    c.setLineDash([6, 4]);
    c.lineWidth = 1.5;
    c.strokeStyle = t['ink-2'];
    for (const [s, name] of [[100, T('median woman')], [-100, T('median man')]]) {
      c.globalAlpha = 0.55;
      c.beginPath(); c.moveTo(0, Y(s)); c.lineTo(plotW, Y(s)); c.stroke();
      c.globalAlpha = 1;
      c.fillText(name, plotW + 8, Y(s));
    }
    c.setLineDash([]);
    if (pts.length < 2) return;
    c.strokeStyle = t.ink;
    c.lineWidth = 2;
    c.lineJoin = c.lineCap = 'round';
    c.beginPath();
    let pen = false, prev = 0;
    for (const [time, s] of pts) {
      if (now - time > windowMs) continue;
      if (pen && time - prev > 2500) pen = false; // a gap: the face left the frame
      if (pen) c.lineTo(Xt(time), Y(s)); else c.moveTo(Xt(time), Y(s));
      pen = true;
      prev = time;
    }
    c.stroke();
    const [lt, ls] = pts[pts.length - 1];
    c.fillStyle = t.surface;
    c.beginPath(); c.arc(Xt(lt), Y(ls), 6, 0, 7); c.fill();
    c.fillStyle = t.ink;
    c.beginPath(); c.arc(Xt(lt), Y(ls), 4, 0, 7); c.fill();
  }
  onLanguage(draw);
  return {
    push(time, score) {
      pts.push([time, score]);
      while (pts.length && time - pts[0][0] > windowMs * 1.2) pts.shift();
      draw();
    },
    draw,
  };
}

// ---- diverging bar rows ----------------------------------------------------------------
// items: [{ key, name, detail?, group? }]. update(values, max) fills the bars in.
export function createRows(host, items, { onHover, describe }) {
  host.replaceChildren();
  const rows = new Map();
  let group = null;
  for (const item of items) {
    if (item.group && item.group !== group) { group = item.group; el('div', { class: 'group-label', text: () => T(item.group) }, host); }
    const row = el('div', { class: 'row pending', tabindex: '0' }, host);
    const name = el('div', { class: 'name', text: () => T(item.name) }, row);
    if (item.detail) el('small', { text: () => T(item.detail) }, name);
    const track = el('div', { class: 'track' }, row);
    const bar = el('div', { class: 'bar pos', style: 'width:0' }, track);
    const marks = { female: el('i', { class: 'mark f', hidden: '' }, track), male: el('i', { class: 'mark m', hidden: '' }, track) };
    const val = el('div', { class: 'val', text: '·' }, row);
    rows.set(item.key, { row, bar, marks, val, item });
    const enter = (e) => {
      if (onHover) onHover(item.key, true);
      const lines = describe && describe(item.key);
      if (lines) {
        const r = row.getBoundingClientRect();
        tip.show(lines, e.clientX ?? r.left + r.width / 2, e.clientY ?? r.bottom);
      }
    };
    const leave = () => { if (onHover) onHover(item.key, false); tip.hide(); };
    row.addEventListener('pointermove', enter);
    row.addEventListener('pointerleave', leave);
    row.addEventListener('focus', enter);
    row.addEventListener('blur', leave);
  }
  return {
    // marks: optional { female: { key: value }, male: { key: value } }, drawn as ticks on the same
    // scale: what the same measurement gives for the median benchmark woman and man
    update(values, max, marks) {
      for (const [key, r] of rows) {
        const v = values[key];
        for (const group of ['female', 'male']) {
          const m = marks && marks[group] ? marks[group][key] : null;
          r.marks[group].hidden = m == null || v == null;
          if (m != null) r.marks[group].style.left = 50 + Math.max(-50, Math.min(50, (m / max) * 50)) + '%';
        }
        r.row.classList.toggle('pending', v == null);
        if (v == null) { r.bar.style.width = '0'; r.val.textContent = '·'; continue; }
        r.bar.className = 'bar ' + (v >= 0 ? 'pos' : 'neg');
        r.bar.style.width = Math.min(50, (Math.abs(v) / max) * 50) + '%';
        r.val.textContent = signed(v);
      }
    },
    order(keys) { for (const k of keys) host.appendChild(rows.get(k).row); },
    highlight(key) { for (const [k, r] of rows) r.row.classList.toggle('hot', k === key); },
  };
}

// ---- part-by-part rows -----------------------------------------------------------------
// One row per isolation view: what the models were shown, where that read ranks among
// benchmark women and among benchmark men seen the same way, and how well the view separates
// the two groups at all.
// Values are calibrated log-odds of "female"; the axis is shared, so rows compare directly.
const LOGIT = [-6, 6];
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const asRead = (logOdds) => { const p = sigmoid(logOdds); return p >= 0.5 ? T`${pct(p)} female` : T`${pct(1 - p)} male`; };
export function createViewRows(host, items, { describe }) {
  host.replaceChildren();
  const rows = new Map();
  let group = null;
  for (const item of items) {
    if (item.group && item.group !== group) { group = item.group; el('div', { class: 'group-label', text: () => T(item.group) }, host); }
    const row = el('div', { class: 'vrow pending', tabindex: '0' }, host);
    // the thumbnail is a button: hover or click it for a large copy of what the models were shown
    const button = el('button', { class: 'thumb', type: 'button', disabled: '', 'aria-expanded': 'false', 'aria-label': () => T`Enlarge: ${T(item.name)}` }, row);
    const thumb = el('canvas', { width: 160, height: 160, 'aria-hidden': 'true' }, button);
    const full = document.createElement('canvas');
    const name = el('div', { class: 'name', text: () => T(item.name) }, row);
    if (item.detail) el('small', { text: () => T(item.detail) }, name);
    const stripHost = el('div', { class: 'strip' }, row);
    const reads = el('div', { class: 'reads' }, row);
    el('i', { class: 'pill' }, reads);
    const readText = el('span', { text: '·' }, reads);
    const shareF = el('div', { class: 'share f', text: '' }, row);
    const shareM = el('div', { class: 'share m', text: '' }, row);
    const auc = el('div', { class: 'auc', text: '' }, row);
    const r = { row, button, thumb, full, stripHost, readText, shareF, shareM, auc, strip: null, ref: null };
    rows.set(item.key, r);
    const said = () => [T(item.name), item.detail && T(item.detail)];
    button.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse' && !button.disabled) zoom.hover(button, full, ...said()); });
    button.addEventListener('pointerleave', () => zoom.leave(button));
    button.addEventListener('click', () => zoom.toggle(button, full, ...said()));
    const enter = (e) => {
      const lines = describe && describe(item.key);
      if (!lines) return;
      const box = row.getBoundingClientRect();
      tip.show(lines, e.clientX ?? box.left + box.width / 2, e.clientY ?? box.bottom);
    };
    for (const node of [name, reads, shareF, shareM, auc]) {
      node.addEventListener('pointermove', enter);
      node.addEventListener('pointerleave', () => tip.hide());
    }
    row.addEventListener('focus', enter);
    row.addEventListener('blur', () => tip.hide());
  }
  return {
    setThumb(key, bitmap) {
      const r = rows.get(key), c = r.thumb.getContext('2d');
      c.clearRect(0, 0, 160, 160);
      r.button.disabled = !bitmap;
      if (!bitmap) { zoom.drop(r.button); return; }
      c.drawImage(bitmap, 0, 0, 160, 160);
      r.full.width = bitmap.width; // kept at full size for the magnifier
      r.full.height = bitmap.height;
      r.full.getContext('2d').drawImage(bitmap, 0, 0);
      zoom.refresh(r.button);
    },
    // data: null while pending, else { ref: { female, male }, auc, weak, value (log-odds or null) }
    update(key, data) {
      const r = rows.get(key);
      r.row.classList.toggle('pending', !data || data.value == null);
      r.row.classList.toggle('weak', !!data && data.weak);
      r.row.removeAttribute('data-read');
      if (data && data.ref !== r.ref) {
        r.ref = data.ref;
        r.strip = createStrip(r.stripHost, data.ref, {
          labels: false, compact: true, domain: LOGIT, ticks: [0],
          title: (s) => T`A read of ${asRead(s)}`,
        });
      }
      r.auc.textContent = data ? data.auc.toFixed(2) : '';
      if (!data || data.value == null) {
        if (r.strip) r.strip.set(null);
        r.readText.textContent = data && data.weak ? T('tells little') : '·';
        r.shareF.textContent = r.shareM.textContent = '';
        return;
      }
      r.strip.set(data.value);
      r.readText.textContent = data.weak ? T('tells little') : asRead(data.value);
      if (!data.weak) r.row.dataset.read = data.value >= 0 ? 'female' : 'male';
      r.shareF.textContent = data.weak ? '' : T`above ${pct(shareBelow(data.ref.female, data.value))}`;
      r.shareM.textContent = data.weak ? '' : T`above ${pct(shareBelow(data.ref.male, data.value))}`;
    },
    reset() {
      for (const [key, r] of rows) {
        this.setThumb(key, null);
        r.row.classList.add('pending');
        r.row.removeAttribute('data-read');
        if (r.strip) r.strip.set(null);
        r.readText.textContent = '·';
        r.shareF.textContent = r.shareM.textContent = '';
      }
    },
  };
}

// ---- shared canvas helpers -------------------------------------------------------------
function grayscale(source, w, h, draw) {
  const c = Object.assign(document.createElement('canvas'), { width: w, height: h });
  const cx = c.getContext('2d', { willReadFrequently: true });
  draw(cx);
  const img = cx.getImageData(0, 0, w, h), d = img.data;
  for (let i = 0; i < d.length; i += 4) d[i] = d[i + 1] = d[i + 2] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  cx.putImageData(img, 0, 0);
  return c;
}
// A small RGBA canvas: one cell per value, hue by sign, opacity by magnitude.
function heatCanvas(values, w, h, max, t, strength = 0.82) {
  const c = Object.assign(document.createElement('canvas'), { width: w, height: h });
  const img = new ImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = values[i] || 0, rgb = v >= 0 ? t.femaleRgb : t.maleRgb;
    img.data.set([rgb[0], rgb[1], rgb[2], Math.round(255 * strength * Math.min(1, Math.abs(v) / (max || 1)))], 4 * i);
  }
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}
const pixelCanvas = (px, n) => {
  const c = Object.assign(document.createElement('canvas'), { width: n, height: n });
  c.getContext('2d').putImageData(new ImageData(px, n, n), 0, 0);
  return c;
};

// ---- face map --------------------------------------------------------------------------
export function createFaceMap(canvas, { onHover }) {
  const size = canvas.width;
  let photo = null, map = null, effects = null, max = 1, hot = -1, outline = null, borders = null, idle = true;

  function draw() {
    const t = theme(), c = canvas.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.imageSmoothingEnabled = true;
    c.fillStyle = t['surface-2'];
    c.fillRect(0, 0, size, size);
    if (!map) return;
    if (photo) c.drawImage(photo, 0, 0);
    if (effects) {
      const perCell = new Float32Array(map.labels.length);
      for (let i = 0; i < perCell.length; i++) perCell[i] = effects[map.labels[i]] || 0;
      c.drawImage(heatCanvas(perCell, map.grid, map.grid, max, t, 0.78), 0, 0, size, size);
    }
    if (!borders) borders = pixelCanvas(borderPixels(map, idle ? [...t['ink-2Rgb'], 150] : [255, 255, 255, 120]), map.grid);
    c.drawImage(borders, 0, 0, size, size);
    if (hot >= 0) {
      const px = new Uint8ClampedArray(map.labels.length * 4);
      for (let i = 0; i < map.labels.length; i++) if (map.labels[i] === hot) px.set(idle ? [...t.inkRgb, 40] : [255, 255, 255, 70], 4 * i);
      c.drawImage(pixelCanvas(px, map.grid), 0, 0, size, size);
    }
    if (outline) {
      c.strokeStyle = idle ? t['ink-2'] : 'rgba(255,255,255,0.8)';
      c.lineWidth = 1.5;
      c.setLineDash([6, 4]);
      c.strokeRect(outline.box[0], outline.box[1], outline.box[2] - outline.box[0], outline.box[3] - outline.box[1]);
      c.setLineDash([]);
      c.font = '500 11px ' + getComputedStyle(document.body).fontFamily;
      c.fillStyle = idle ? t['ink-2'] : 'rgba(255,255,255,0.9)';
      c.textBaseline = 'top';
      c.fillText(outline.label, Math.max(4, outline.box[0] + 5), Math.max(4, outline.box[1] + 5));
    }
    if (idle) {
      // name the regions on the schematic face: context labels in place, features on leaders
      const font = '500 11px ' + getComputedStyle(document.body).fontFamily;
      c.font = font;
      c.textBaseline = 'middle';
      c.fillStyle = t.ink;
      c.textAlign = 'center';
      for (const [id, x, y] of [['background', 54, 24], ['hair', 224, 62], ['sides', 388, 176], ['neck', 224, 404]]) c.fillText(T(REGIONS.find((r) => r.id === id).name), x, y);
      const mid = size / 2;
      const centroid = (label, side) => {
        let sx = 0, sy = 0, n = 0;
        for (let i = 0; i < map.labels.length; i++) {
          if (map.labels[i] !== label) continue;
          const x = ((i % map.grid) + 0.5) * map.cell;
          if ((side < 0 && x > mid) || (side > 0 && x < mid)) continue;
          sx += x; sy += (Math.floor(i / map.grid) + 0.5) * map.cell; n++;
        }
        return n ? [sx / n, sy / n] : null;
      };
      const leaders = [['forehead', -1, 136], ['brows', -1, 164], ['eyes', -1, 192], ['cheeks', -1, 228], ['jawline', -1, 258], ['nose', 1, 216], ['upperLip', 1, 242], ['lips', 1, 266], ['chin', 1, 292]];
      c.strokeStyle = t['ink-2'];
      c.lineWidth = 1;
      for (const [id, side, y] of leaders) {
        const index = REGIONS.findIndex((r) => r.id === id), p = centroid(index, id === 'forehead' || id === 'chin' || id === 'nose' || id === 'upperLip' || id === 'lips' ? 0 : side);
        if (!p) continue;
        const x = side < 0 ? 112 : 336;
        c.textAlign = side < 0 ? 'right' : 'left';
        c.fillStyle = t.ink;
        c.fillText(T(REGIONS[index].name), x, y);
        c.beginPath(); c.moveTo(x + side * -5, y); c.lineTo(p[0], p[1]); c.stroke();
        c.fillStyle = t['ink-2'];
        c.beginPath(); c.arc(p[0], p[1], 2, 0, 7); c.fill();
      }
      c.textAlign = 'start';
    }
  }

  const locate = (e) => {
    const r = canvas.getBoundingClientRect();
    return map ? regionAt(map, ((e.clientX - r.left) / r.width) * size, ((e.clientY - r.top) / r.height) * size) : -1;
  };
  canvas.addEventListener('pointermove', (e) => onHover(locate(e), e.clientX, e.clientY));
  canvas.addEventListener('pointerleave', () => onHover(-1));
  onLanguage(draw); // the schematic face names its regions

  return {
    setFrame(stageBitmap, regionMap, isIdle) {
      map = regionMap;
      idle = !!isIdle;
      borders = null;
      effects = null;
      photo = stageBitmap ? grayscale(stageBitmap, size, size, (cx) => cx.drawImage(stageBitmap, 0, 0, size, size)) : null;
      draw();
    },
    setEffects(values, maxAbs) { effects = values; max = maxAbs; draw(); },
    setOutline(o) { outline = o; draw(); },
    highlight(index) { if (hot !== index) { hot = index; draw(); } },
    redraw() { borders = null; draw(); },
  };
}

// ---- class-activation / occlusion panel ------------------------------------------------
// onOcclusion(id): the reader has opened the occlusion check; its map arrives through setMap()
// (possibly it is there already: the page works these maps out ahead of time).
export function createCamPanel(host, model, { onOcclusion }) {
  const size = 256;
  const head = el('div', { class: 'cam-head' }, host);
  el('strong', { text: model.short }, head);
  const sub = el('span', { text: () => T`${model.camSize}×${model.camSize} cells` }, head);
  const canvas = el('canvas', { width: size, height: size, tabindex: '0', 'aria-label': () => T`${T(model.name)}: contribution of each cell of its input` }, host);
  const foot = el('div', { class: 'cam-foot' }, host);
  const seg = el('div', { class: 'seg', role: 'group', 'aria-label': () => T('Map type') }, foot);
  const bCam = el('button', { type: 'button', 'aria-pressed': 'true', text: () => T('Activation map') }, seg);
  const bOcc = el('button', { type: 'button', 'aria-pressed': 'false', text: () => T('Occlusion check') }, seg);
  const info = el('span', { text: () => T('Explain a frame first') }, foot);
  let view = null, maps = {}, kind = 'cam', idle = false, broken = false;

  function draw() {
    const t = theme(), c = canvas.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = t['surface-2'];
    c.fillRect(0, 0, size, size);
    if (!view) return;
    c.drawImage(view, 0, 0);
    const m = maps[kind];
    if (!m) return;
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = 'high';
    // draw with half-cell overhang so cell centres line up after smoothing
    const cell = size / m.grid;
    c.drawImage(heatCanvas(m.values, m.grid, m.grid, m.max, t), 0, 0, size, size);
    c.strokeStyle = 'rgba(255,255,255,0.16)';
    c.lineWidth = 1;
    c.beginPath();
    for (let i = 1; i < m.grid; i++) { c.moveTo(i * cell + 0.5, 0); c.lineTo(i * cell + 0.5, size); c.moveTo(0, i * cell + 0.5); c.lineTo(size, i * cell + 0.5); }
    c.stroke();
  }
  function setKind(k) {
    kind = k;
    bCam.setAttribute('aria-pressed', String(k === 'cam'));
    bOcc.setAttribute('aria-pressed', String(k === 'occ'));
    const m = maps[k];
    sub.textContent = T`${m ? m.grid : model.camSize}×${m ? m.grid : model.camSize} cells`;
    const strongest = () => T`strongest cell ${signed(m.peak, 1)} points`;
    info.textContent = idle || !view ? T('What this model is shown')
      : k === 'occ' ? (broken ? T('The occlusion check failed. Click it to try again.') : m && !m.partial ? strongest() : T('Running…'))
      : m ? strongest() + T` · cells total ${signed(m.total)}` + (m.read == null ? '' : T`, read ${signed(m.read)}`) : '';
    // a small spinner on the switch until the occlusion map is ready to show
    bOcc.classList.toggle('pending', !!view && !idle && !broken && !(maps.occ && !maps.occ.partial));
    draw();
  }
  bCam.addEventListener('click', () => setKind('cam'));
  bOcc.addEventListener('click', () => {
    if (!view || idle) return;
    broken = false;
    setKind('occ');
    if (!maps.occ || maps.occ.partial) onOcclusion(model.id);
  });
  canvas.addEventListener('pointermove', (e) => {
    const m = maps[kind];
    if (!m) return;
    const r = canvas.getBoundingClientRect();
    const gx = Math.min(m.grid - 1, Math.floor(((e.clientX - r.left) / r.width) * m.grid));
    const gy = Math.min(m.grid - 1, Math.floor(((e.clientY - r.top) / r.height) * m.grid));
    const v = m.values[gy * m.grid + gx];
    tip.show([
      { title: T`${model.short} · row ${gy + 1}, column ${gx + 1}` },
      { label: v > 0 ? T('pushes female') : v < 0 ? T('pushes male') : T('no push'), value: T`${signed(v, 1)} points` },
      { dim: kind === 'cam' ? T("This cell's part of the cells' total") : T('Score lost when this cell is hidden') },
    ], e.clientX, e.clientY);
  });
  canvas.addEventListener('pointerleave', () => tip.hide());
  onLanguage(() => setKind(kind)); // the line under the map is written from the panel's state

  return {
    // stage: ImageBitmap; M: stage -> model input matrix
    setFrame(stage, M) {
      const k = size / model.inputSize;
      view = grayscale(stage, size, size, (cx) => {
        cx.fillStyle = '#000';
        cx.fillRect(0, 0, size, size);
        cx.setTransform(k * M[0], k * M[1], k * M[2], k * M[3], k * M[4], k * M[5]);
        cx.drawImage(stage, 0, 0);
      });
      maps = {};
      idle = broken = false;
      setKind('cam');
    },
    // Before any frame: the schematic face, framed the way this model frames it.
    setIdle(map, M) {
      const t = theme(), k = size / model.inputSize;
      view = Object.assign(document.createElement('canvas'), { width: size, height: size });
      const cx = view.getContext('2d');
      cx.fillStyle = t['surface-2'];
      cx.fillRect(0, 0, size, size);
      cx.setTransform(k * M[0], k * M[1], k * M[2], k * M[3], k * M[4], k * M[5]);
      cx.drawImage(pixelCanvas(borderPixels(map, [...t['ink-2Rgb'], 170]), map.grid), 0, 0, map.grid * map.cell, map.grid * map.cell);
      maps = {};
      idle = true;
      setKind('cam');
    },
    isIdle: () => idle,
    kind: () => kind,
    // values in score points, row-major grid x grid; partial: rows still to come are zero;
    // read: the model's read score, shown beside the cells' total (activation map only)
    setMap(which, values, grid, partial, read) {
      let max = 0, peak = 0, total = 0;
      for (const v of values) { total += v; if (Math.abs(v) > max) { max = Math.abs(v); peak = v; } }
      maps[which] = { values, grid, max, peak, total, read, partial: !!partial };
      if (which === 'occ') broken = false;
      setKind(kind);
    },
    clearMap(which) { delete maps[which]; if (which === 'occ') broken = false; setKind(kind); },
    // the occlusion check for the way of hiding on show did not finish
    failed() { delete maps.occ; broken = true; setKind(kind); },
    redraw: draw,
  };
}

// Stage-space rectangle a model's input covers (for drawing its outline on the face map).
export function cropBox(M, inputSize) {
  const inv = invert(M);
  const p = [apply(inv, 0, 0), apply(inv, inputSize, 0), apply(inv, 0, inputSize), apply(inv, inputSize, inputSize)];
  return [Math.min(...p.map((q) => q[0])), Math.min(...p.map((q) => q[1])), Math.max(...p.map((q) => q[0])), Math.max(...p.map((q) => q[1]))];
}
