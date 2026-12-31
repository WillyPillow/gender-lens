// Languages. English is the source: every sentence in the code and in index.html is written in
// English, and a translation maps each English source string to its own (js/lang/*.js). A
// string with values in it is written as a tagged template, T`above ${x} of women`; its key is
// the template with numbered holes, "above {0} of women", so a translation can put the values
// in another order.
//
// Switching language does not reload the page. Text reaches the page in three ways, and each
// has its way back:
//   - index.html: every text node (and aria-label) is remembered in English when the page starts;
//   - say(node, () => T`...`), rich(node, () => ...) and el({ text: () => ... }): the function
//     is kept with the text it wrote and run again;
//   - text worked out from the page's state (the live read, the analysis, canvases): the code
//     that draws it registers with onLanguage() and draws again.

import zhTW from './lang/zh-TW.js';

export const LANGUAGES = [
  { id: 'en', name: 'English', html: 'en', dict: null },
  { id: 'zh-TW', name: '繁體中文', html: 'zh-Hant-TW', dict: zhTW },
];
const byId = Object.fromEntries(LANGUAGES.map((l) => [l.id, l]));
const STORE = 'gender-lens.language';

// The language to start in: ?lang=, then the last one chosen here, then the browser's.
function initial() {
  try {
    const asked = new URLSearchParams(location.search).get('lang');
    if (asked && byId[asked]) return asked;
  } catch { /* no address to read */ }
  try {
    const kept = localStorage.getItem(STORE);
    if (kept && byId[kept]) return kept;
  } catch { /* storage is closed to this page */ }
  // Chinese written in traditional characters; the first language the reader lists decides
  const first = (navigator.languages && navigator.languages[0]) || navigator.language || '';
  return /^zh-(TW|HK|MO|Hant)/i.test(first) ? 'zh-TW' : 'en';
}
let lang = initial();
export const language = () => lang;

const missing = new Set(); // source strings asked for that the translation does not have
export const missingKeys = () => [...missing];

const keys = new WeakMap(); // a template's strings -> its key
const fill = (text, values) => text.replace(/\{(\d+)\}/g, (_, i) => values[Number(i)]);
function keyOf(strings) {
  if (typeof strings === 'string') return strings;
  let key = keys.get(strings);
  if (key == null) {
    key = strings.reduce((all, part, i) => all + (i ? `{${i - 1}}` : '') + part, '');
    keys.set(strings, key);
  }
  return key;
}
function lookup(key, english, values) {
  const dict = byId[lang].dict;
  let text = english;
  if (dict && key) {
    if (Object.hasOwn(dict, key)) text = dict[key];
    else missing.add(key);
  }
  return values.length ? fill(text, values) : text;
}
// T`text ${value} text`, or T('text'), or T('text {0}', value).
export function T(strings, ...values) {
  const key = keyOf(strings);
  return lookup(key, key, values);
}
// The same English sometimes needs two translations: T.in('votes')`${n} female` is looked up as
// "[votes] {0} female", and reads "{0} female" in English.
T.in = (context) => (strings, ...values) => lookup(`[${context}] ${keyOf(strings)}`, keyOf(strings), values);

// A name from a list of data (a measurement's "thinner", say) may read differently for one item:
// T.of('lipFullness', 'thinner') uses the entry "[lipFullness] thinner" if the translation has
// one, and the plain "thinner" otherwise.
T.of = (id, text) => {
  const dict = byId[lang].dict, key = `[${id}] ${text}`;
  return dict && Object.hasOwn(dict, key) ? dict[key] : T(text);
};

// Marks a string that is translated where it is shown (a name handed to a chart, say), so that
// tools/i18n_check.js finds it. It changes nothing.
export const N = (text) => text;
const sources = new Set(); // every string of index.html, as adopted
export const staticKeys = () => [...sources];

// ---- text that follows the language --------------------------------------------------------
const run = (v) => (typeof v === 'function' ? v() : v);
// Sets a node's text. Given a function, the text is kept on a text node of its own, which is
// rewritten when the language changes; anything that later writes to the node replaces it.
export function say(node, text) {
  if (typeof text !== 'function') { node.textContent = text; return; }
  const leaf = document.createTextNode(text());
  leaf.relabel = () => { leaf.nodeValue = text(); };
  node.replaceChildren(leaf);
}
// A text node of its own that follows the language, to put beside other children.
export function phrase(text) {
  const leaf = document.createTextNode(text());
  leaf.relabel = () => { leaf.nodeValue = text(); };
  return leaf;
}
// The same for an attribute.
export function sayAttr(node, name, value) {
  if (typeof value === 'function') (node.relabelAttrs ||= {})[name] = value;
  else if (node.relabelAttrs) delete node.relabelAttrs[name];
  node.setAttribute(name, run(value));
}

const CJK_MARK = /^[\u3000-\u303F\uFF00-\uFFEF]/, CJK_END = /[\u3000-\u303F\uFF00-\uFFEF]$/;
// One text node of index.html, in the language chosen. The white space around it is kept, except
// where it would open a gap beside full-width punctuation.
function staticText(node) {
  const en = node.sourceText, core = en.trim().replace(/\s+/g, ' ');
  if (lang === 'en') return en;
  const context = node.parentNode && node.parentNode.getAttribute('data-context'); // <span data-context="what-if">Change</span>
  const text = context ? T.in(context)(core) : T(core);
  let lead = /^\s/.test(en) ? ' ' : '', trail = /\s$/.test(en) ? ' ' : '';
  const before = node.previousSibling;
  if (CJK_MARK.test(text) || (before && before.nodeType === 1 && CJK_END.test(before.textContent.trim()))) lead = '';
  if (CJK_END.test(text) && !node.nextSibling) trail = '';
  return lead + text + trail;
}
const STATIC_ATTRS = ['aria-label'];
// Remember index.html as written. Run once, before anything else writes to the page.
function adopt(root) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    if (node.nodeType === 3) {
      if (node.nodeValue.trim() && !node.parentNode.closest('script, style, [data-no-translate]')) {
        node.sourceText = node.nodeValue;
        const context = node.parentNode.getAttribute('data-context');
        sources.add((context ? `[${context}] ` : '') + node.nodeValue.trim().replace(/\s+/g, ' '));
      }
    } else for (const name of STATIC_ATTRS) {
      if (node.hasAttribute(name) && !node.closest('[data-no-translate]')) { (node.sourceAttrs ||= {})[name] = node.getAttribute(name); sources.add(node.getAttribute(name)); }
    }
  }
}
function relabel(root) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  const todo = [];
  for (let node = walk.nextNode(); node; node = walk.nextNode()) todo.push(node); // collected first: relabelling replaces nodes
  for (const node of todo) {
    if (!node.isConnected) continue; // replaced by a relabel further up
    if (node.nodeType === 3) { if (node.sourceText != null) node.nodeValue = staticText(node); else if (node.relabel) node.relabel(); continue; }
    if (node.sourceAttrs) for (const [name, en] of Object.entries(node.sourceAttrs)) node.setAttribute(name, T(en));
    if (node.relabelAttrs) for (const [name, value] of Object.entries(node.relabelAttrs)) node.setAttribute(name, value());
    if (node.relabel) node.relabel();
  }
}

const listeners = [];
// fn is run after each change of language: for text that is drawn from the page's state.
export function onLanguage(fn) { listeners.push(fn); }

export function setLanguage(id) {
  if (!byId[id]) return;
  lang = id;
  try { localStorage.setItem(STORE, id); } catch { /* not kept: the choice lasts for this visit */ }
  apply();
}
function apply() {
  document.documentElement.lang = byId[lang].html;
  relabel(document.body);
  for (const fn of listeners) fn();
}

// index.html is parsed before a module runs, so this sees the page as written.
adopt(document.body);
if (lang !== 'en') apply();
