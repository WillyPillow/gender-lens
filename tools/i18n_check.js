// Checks a translation against the page: every English source string the page can show must
// have an entry in web/js/lang/<language>.js, and every entry must still be used.
//
//   node tools/i18n_check.js                 # zh-TW: lists what is missing, unused or malformed
//   node tools/i18n_check.js --missing       # prints the missing keys as entries to fill in
//
// Source strings come from four places (see web/js/i18n.js):
//   - T`...`, T('...'), T.in('context')`...` and N('...') in web/js/*.js (read with acorn);
//   - names, details and groups in the data modules (regions.js, engine.js, measures.js);
//   - the text shown from web/models/models.json and extras.json;
//   - the text nodes and aria-labels of web/index.html (read in a headless browser).
// Needs acorn and playwright where Node can find them.
const fs = require('fs');
const path = require('path');
const need = (name) => { try { return require(name); } catch { try { return require(path.join('/opt/node-tools/node_modules', name)); } catch { console.error(`${name} is not installed: npm install ${name}`); process.exit(2); } } };
const acorn = need('acorn');
const { chromium } = need('playwright');

const WEB = path.join(__dirname, '..', 'web');
const LANG = (process.argv.find((a) => /^--lang=/.test(a)) || '--lang=zh-TW').slice(7);
const keys = new Map(); // key -> where it comes from
const ids = new Set(); // ids of measurements and concepts: "[id] text" may translate a text for one of them (T.of)
const add = (key, from) => { if (typeof key === 'string' && key.trim()) { if (!keys.has(key)) keys.set(key, from); } };

function walk(node, visit) {
  if (!node || typeof node.type !== 'string') return;
  visit(node);
  for (const v of Object.values(node)) {
    if (Array.isArray(v)) v.forEach((c) => walk(c, visit));
    else if (v && typeof v.type === 'string') walk(v, visit);
  }
}
const templateKey = (quasi) => quasi.quasis.reduce((all, q, i) => all + (i ? `{${i - 1}}` : '') + q.value.cooked, '');
const literal = (n) => (n && n.type === 'Literal' && typeof n.value === 'string' ? n.value : n && n.type === 'TemplateLiteral' && !n.expressions.length ? n.quasis[0].value.cooked : null);

// ---- the code -------------------------------------------------------------------------------
for (const file of ['main.js', 'charts.js', 'extras.js']) {
  const ast = acorn.parse(fs.readFileSync(path.join(WEB, 'js', file), 'utf8'), { ecmaVersion: 'latest', sourceType: 'module' });
  walk(ast, (n) => {
    if (n.type === 'TaggedTemplateExpression') {
      if (n.tag.type === 'Identifier' && n.tag.name === 'T') add(templateKey(n.quasi), file);
      const t = n.tag;
      if (t.type === 'CallExpression' && t.callee.type === 'MemberExpression' && t.callee.object.name === 'T' && t.callee.property.name === 'in') add(`[${literal(t.arguments[0])}] ${templateKey(n.quasi)}`, file);
    } else if (n.type === 'CallExpression' && n.callee.type === 'Identifier' && (n.callee.name === 'T' || n.callee.name === 'N')) {
      const text = literal(n.arguments[0]);
      if (text != null) add(text, file);
    }
  });
}
// ---- names in the data modules ------------------------------------------------------------------
for (const [file, lists] of [['regions.js', ['REGIONS', 'VIEWS']], ['engine.js', ['WHAT_IFS']], ['measures.js', ['MEASURES']]]) {
  const ast = acorn.parse(fs.readFileSync(path.join(WEB, 'js', file), 'utf8'), { ecmaVersion: 'latest', sourceType: 'module' });
  walk(ast, (n) => {
    if (n.type !== 'VariableDeclarator' || !lists.includes(n.id.name)) return;
    walk(n.init, (p) => {
      if (p.type === 'Property' && ['name', 'detail', 'low', 'high'].includes(p.key.name) && literal(p.value) != null) add(literal(p.value), file);
      if (p.type === 'Property' && p.key.name === 'id' && literal(p.value) != null) ids.add(literal(p.value));
      if (p.type === 'Property' && p.key.name === 'group' && literal(p.value) != null && n.id.name !== 'REGIONS') add(literal(p.value), file); // a region's group is an id
    });
  });
}
// ---- text from the data files --------------------------------------------------------------------
const cfg = JSON.parse(fs.readFileSync(path.join(WEB, 'models', 'models.json'), 'utf8'));
for (const m of cfg.models) {
  add(m.name, 'models.json');
  for (const k of ['kind', 'sees', 'trainedOn', 'note', 'source', 'license']) add(m.about[k], 'models.json');
  for (const g of Object.keys(m.stats.byGroup)) add(g, 'models.json');
}
if (cfg.second) add(cfg.second.about, 'models.json');
const extrasFile = path.join(WEB, 'models', 'extras.json');
if (fs.existsSync(extrasFile)) {
  const x = JSON.parse(fs.readFileSync(extrasFile, 'utf8'));
  if (x.rating) for (const t of [x.rating.low, x.rating.high, '0 · ' + x.rating.low, '100 · ' + x.rating.high]) add(t, 'extras.json');
  for (const c of x.concepts.items) { ids.add(c.id); for (const k of ['group', 'name', 'low', 'high']) add(c[k], 'extras.json'); }
  for (const d of x.concepts.dropped || []) add(d.name, 'extras.json');
}

(async () => {
  // ---- index.html, as the page adopts it (web/js/i18n.js, adopt) ---------------------------------
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ javaScriptEnabled: false })).newPage();
  await page.goto('file://' + path.join(WEB, 'index.html'));
  const fromPage = await page.evaluate(() => {
    const out = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      if (node.nodeType === 3) {
        const context = node.parentNode.getAttribute('data-context');
        if (node.nodeValue.trim() && !node.parentNode.closest('script, style, [data-no-translate]')) out.push((context ? `[${context}] ` : '') + node.nodeValue.trim().replace(/\s+/g, ' '));
      }
      else if (node.hasAttribute('aria-label') && !node.closest('[data-no-translate]')) out.push(node.getAttribute('aria-label'));
    }
    return out;
  });
  await browser.close();
  for (const t of fromPage) add(t, 'index.html');

  // ---- the translation ----------------------------------------------------------------------------
  const source = fs.readFileSync(path.join(WEB, 'js', 'lang', LANG + '.js'), 'utf8');
  const dict = new Function(source.replace(/export\s+default/, 'return'))();
  const missing = [...keys.keys()].filter((k) => !Object.hasOwn(dict, k));
  const forOne = (k) => { const m = /^\[([^\]]+)\] (.*)$/s.exec(k); return m && ids.has(m[1]) && keys.has(m[2]); };
  const unused = Object.keys(dict).filter((k) => !keys.has(k) && !forOne(k));
  const holes = (t) => [...new Set((t.match(/\{\d+\}/g) || []))].sort().join();
  const malformed = Object.entries(dict).filter(([k, v]) => typeof v !== 'string' || holes(k.replace(/^\[[^\]]+\] /, '')) !== holes(v));
  if (process.argv.includes('--missing')) {
    let from = null;
    for (const k of missing) { if (keys.get(k) !== from) { from = keys.get(k); console.log(`  // ${from}`); } console.log(`  ${JSON.stringify(k)}: '',`); }
    return;
  }
  console.log(`${keys.size} source strings, ${Object.keys(dict).length} translated (${LANG})`);
  for (const [title, list] of [['missing', missing], ['unused', unused], ['values in the key and in the translation differ', malformed.map((e) => e[0])]]) {
    console.log(`${title}: ${list.length}`);
    for (const k of list.slice(0, 40)) console.log('   ' + JSON.stringify(k).slice(0, 150));
  }
  process.exit(missing.length || unused.length || malformed.length ? 1 : 0);
})();
