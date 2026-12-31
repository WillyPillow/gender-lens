// Runs the app's own measurement (lens.measure) over the faces that
// `python tools/calibrate_views.py export` wrote, and appends one JSON line per face.
// The app must be running: `python serve.py`. Safe to stop and start again.
//
//   node tools/measure_views.js [--set NAME] [--regions N] [--limit N] [--outlines N] [--url http://127.0.0.1:8000/]
//
// --set faces (default): every view, all models; with --regions N also region deletion on the first N faces (slower; default 200).
// --set retest: the altered copies of some of those faces (views only), for the noise estimate.
// The other sets are for tools/fit_parts.py and also keep MobileCLIP's embedding of every view:
// --set parts-test:   the same faces again, MobileCLIP only, with the outline control (pass the same --limit as for faces)
// --set parts-retest: the altered copies again, MobileCLIP only
// --set parts:        the extra faces `python tools/fit_parts.py export` wrote, MobileCLIP only; --outlines N adds the outline control on the first N
// --set parts-celeba: every second CelebA photo of the second source, all models
// --set parts-outlines: the test faces once more, all models, with the outline control (for the study; --limit 220 is enough)
// --set parts-omi:    every second face of the human-rated set, all models (for the study)
// --set parts-glance: the glance test on the first faces, keeping the embedding at each size (for tools/fit_reads.py)
// --set parts-regions: region deletion once more on the first faces (pass the --regions used for faces), keeping the embedding with each region hidden
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const arg = (name, fallback) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; };
const CACHE = path.join(__dirname, '.cache'), WORK = path.join(CACHE, 'views'), PARTS = path.join(CACHE, 'parts');
const ALL = Infinity;
const SETS = {
  faces: { dir: path.join(WORK, 'faces'), manifest: path.join(WORK, 'manifest.json'), out: path.join(WORK, 'measurements.jsonl'), regions: Number(arg('regions', 200)) },
  retest: { dir: path.join(WORK, 'retest'), manifest: path.join(WORK, 'manifest_retest.json'), out: path.join(WORK, 'measurements_retest.jsonl') },
  'parts-test': { dir: path.join(WORK, 'faces'), manifest: path.join(WORK, 'manifest.json'), out: path.join(PARTS, 'test.jsonl'), only: ['mobileclip'], embeddings: true, outlines: ALL },
  'parts-retest': { dir: path.join(WORK, 'retest'), manifest: path.join(WORK, 'manifest_retest.json'), out: path.join(PARTS, 'retest.jsonl'), only: ['mobileclip'], embeddings: true },
  parts: { dir: path.join(PARTS, 'faces'), manifest: path.join(PARTS, 'manifest.json'), out: path.join(PARTS, 'train.jsonl'), only: ['mobileclip'], embeddings: true, outlines: Number(arg('outlines', 0)) },
  'parts-celeba': { dir: path.join(CACHE, 'celeba', 'images'), manifest: path.join(CACHE, 'celeba', 'manifest.json'), out: path.join(PARTS, 'celeba.jsonl'), embeddings: true, step: 2 },
  'parts-outlines': { dir: path.join(WORK, 'faces'), manifest: path.join(WORK, 'manifest.json'), out: path.join(PARTS, 'test_outlines.jsonl'), embeddings: true, outlines: ALL },
  'parts-regions': { dir: path.join(WORK, 'faces'), manifest: path.join(WORK, 'manifest.json'), out: path.join(PARTS, 'regions.jsonl'), embeddings: true, sections: ['regions'], first: Number(arg('regions', 200)) },
  'parts-glance': { dir: path.join(WORK, 'faces'), manifest: path.join(WORK, 'manifest.json'), out: path.join(PARTS, 'glance.jsonl'), embeddings: true, sections: ['glance'] },
  'parts-omi': { dir: path.join(CACHE, 'omi', 'padded'), manifest: null, out: path.join(PARTS, 'omi.jsonl'), embeddings: true, step: 2 },
};
const SET = SETS[arg('set', 'faces')];
if (!SET) { console.error('unknown --set; one of:', Object.keys(SETS).join(', ')); process.exit(1); }
const OUT = arg('out', SET.out), URL_ = arg('url', 'http://127.0.0.1:8000/'), LIMIT = Math.min(Number(arg('limit', Infinity)), SET.first || Infinity);

(async () => {
  const listed = SET.manifest
    ? JSON.parse(fs.readFileSync(SET.manifest, 'utf8'))
    : fs.readdirSync(SET.dir).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).map((file) => ({ file }));
  const manifest = listed.filter((_, i) => i % (SET.step || 1) === 0);
  const done = new Set(fs.existsSync(OUT) ? fs.readFileSync(OUT, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).file) : []);
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(URL_, { waitUntil: 'load' });
  const info = await page.evaluate(() => window.lens.ready);
  console.log('app ready,', info.threads, 'thread(s);', done.size, 'of', Math.min(manifest.length, LIMIT), 'already measured');
  const t0 = Date.now();
  let n = 0;
  for (const [index, face] of manifest.entries()) {
    if (index >= LIMIT) break;
    if (done.has(face.file)) continue;
    const b64 = fs.readFileSync(path.join(SET.dir, face.file)).toString('base64');
    const sections = SET.sections || ['views'].concat(index < (SET.regions || 0) ? ['regions'] : [], index < (SET.outlines || 0) ? ['outlines'] : []);
    const r = await page.evaluate(async ([b64, sections, only]) => {
      const bin = atob(b64), bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return window.lens.measure(new Blob([bytes]), sections, only);
    }, [b64, sections, SET.only || null]);
    const row = r ? { file: face.file, margins: r.margins, views: r.views } : { file: face.file, views: null };
    if (r && sections.includes('regions')) row.regions = r.regions;
    if (r && SET.embeddings) Object.assign(row, { emb: r.viewEmb, outlines: r.outlines || {}, whole: r.embedding });
    if (r && r.regionEmb) row.regionEmb = r.regionEmb;
    if (r && sections.includes('glance')) Object.assign(row, { glance: r.glance, glanceEmb: r.glanceEmb || {} });
    fs.appendFileSync(OUT, JSON.stringify(row) + '\n');
    if (++n % 20 === 0) console.log(n, 'faces,', ((Date.now() - t0) / n / 1000).toFixed(2), 's each');
  }
  console.log('done:', n, 'faces in', Math.round((Date.now() - t0) / 1000), 's');
  await browser.close();
})();
