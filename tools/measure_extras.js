// Runs the app's own measurement (lens.measure) over a folder of pictures and appends one JSON
// line per picture: full-frame margins, the CLIP embedding, the 478 landmarks with depth, region
// tones, head pose and, with --glance, the margins at each glance size.
// tools/fit_extras.py turns these into the reference curves for the named measurements, the
// named concepts, the human-rated scale, the glance test and the head-turn sweep.
// The app must be running: `python serve.py`. Safe to stop and start again.
//
//   node tools/measure_extras.js --dir <folder> --out <file.jsonl> [--manifest <file.json>] [--glance] [--limit N]
//
// --manifest: JSON list of { file } to measure, in order (default: every picture in the folder).
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const arg = (name, fallback) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; };
const DIR = arg('dir'), OUT = arg('out'), URL_ = arg('url', 'http://127.0.0.1:8000/'), LIMIT = Number(arg('limit', Infinity));
const SECTIONS = process.argv.includes('--glance') ? ['glance'] : [];

(async () => {
  const files = arg('manifest')
    ? JSON.parse(fs.readFileSync(arg('manifest'), 'utf8')).map((f) => f.file)
    : fs.readdirSync(DIR).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true }));
  const done = new Set(fs.existsSync(OUT) ? fs.readFileSync(OUT, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).file) : []);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(URL_, { waitUntil: 'load' });
  const info = await page.evaluate(() => window.lens.ready);
  console.log('app ready,', info.threads, 'thread(s);', done.size, 'of', files.length, 'already measured');
  const t0 = Date.now();
  let n = 0;
  for (const [index, file] of files.entries()) {
    if (index >= LIMIT) break;
    if (done.has(file)) continue;
    const b64 = fs.readFileSync(path.join(DIR, file)).toString('base64');
    const r = await page.evaluate(async ([b64, sections]) => {
      const bin = atob(b64), bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const r = await window.lens.measure(new Blob([bytes]), sections);
      return r && { margins: r.margins, glance: r.glance, pose: r.pose, tones: r.tones, points3: r.points3, embedding: r.embedding.map((v) => Math.round(v * 1e5) / 1e5) };
    }, [b64, SECTIONS]);
    fs.appendFileSync(OUT, JSON.stringify(r ? { file, ...r } : { file, margins: null }) + '\n');
    if (++n % 20 === 0) console.log(n, 'pictures,', ((Date.now() - t0) / n / 1000).toFixed(2), 's each');
  }
  console.log('done:', n, 'pictures in', Math.round((Date.now() - t0) / 1000), 's');
  await browser.close();
})();
