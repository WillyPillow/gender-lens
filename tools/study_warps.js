// Runs the app's own warps (lens.warps) over a folder of pictures and appends one JSON line per
// picture: every tab's read of the picture as it is and with each measurement moved a step down
// and a step up. With --again, each warped picture is also given back to the landmark tracker
// and measured afresh, which says how much of the intended change the tracker sees.
// tools/study_warps.py summarises the result. The app must be running: `python serve.py`.
//
// --only takes measurement ids, or "tone" for the five tones (which are shaded, not warped).
//
//   node tools/study_warps.js --dir <folder> --out <file.jsonl> [--manifest <file.json>] [--limit N] [--again] [--only tone|id,id]
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const arg = (name, fallback) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; };
const DIR = arg('dir'), OUT = arg('out'), URL_ = arg('url', 'http://127.0.0.1:8000/'), LIMIT = Number(arg('limit', Infinity)), AGAIN = process.argv.includes('--again');
const TONES = ['eyeContrast', 'browContrast', 'lipContrast', 'lipRedness', 'lowerShade'];
const ONLY = arg('only') ? (arg('only') === 'tone' ? TONES : arg('only').split(',')) : null;

(async () => {
  const files = arg('manifest')
    ? JSON.parse(fs.readFileSync(arg('manifest'), 'utf8')).map((f) => f.file)
    : fs.readdirSync(DIR).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true }));
  const done = new Set(fs.existsSync(OUT) ? fs.readFileSync(OUT, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).file) : []);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(URL_, { waitUntil: 'load' });
  await page.evaluate(() => window.lens.ready);
  console.log('app ready;', done.size, 'of', Math.min(files.length, LIMIT), 'already done');
  const t0 = Date.now();
  let n = 0;
  for (const [index, file] of files.entries()) {
    if (index >= LIMIT) break;
    if (done.has(file)) continue;
    const b64 = fs.readFileSync(path.join(DIR, file)).toString('base64');
    const r = await page.evaluate(async ([b64, again, only]) => {
      const bin = atob(b64), bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return window.lens.warps(new Blob([bytes]), [-1, 1], again, only);
    }, [b64, AGAIN, ONLY]);
    fs.appendFileSync(OUT, JSON.stringify(r ? { file, ...r } : { file, reads: null }) + '\n');
    if (++n % 10 === 0) console.log(n, 'pictures,', ((Date.now() - t0) / n / 1000).toFixed(1), 's each');
  }
  console.log('done:', n, 'pictures in', Math.round((Date.now() - t0) / 1000), 's');
  await browser.close();
})();
