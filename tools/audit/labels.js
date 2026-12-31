// What the page itself displays, word and colour, for labelled photos from a source it was not
// calibrated on (the CelebA sample in tools/.cache/celeba, every fifth photo, no picking).
//
//   python serve.py &
//   node tools/audit/labels.js [port]
//
// A reversed sign, a swapped label or a hidden offset anywhere between a model's output and the
// screen would show here as labelled men under "Female" or labelled women under "Male".
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const dir = path.join(__dirname, '..', '.cache', 'celeba'), port = process.argv[2] || '8000';
(async () => {
  const man = JSON.parse(fs.readFileSync(dir + '/manifest.json', 'utf8'));
  // every 5th photo, in manifest order: no picking
  const rows = man.filter((_, i) => i % 5 === 0);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  await page.goto(`http://127.0.0.1:${port}/`); await page.evaluate(() => window.lens.ready);
  const out = [];
  for (const r of rows) {
    const before = await page.evaluate(() => window.lens.liveReads());
    await page.setInputFiles('#file', `${dir}/images/${r.file}`);
    const ok = await page.waitForFunction((b) => window.lens.liveReads() > b || /No face found/.test(document.querySelector('.status')?.textContent || ''), before, { timeout: 60000 }).then(() => true).catch(() => false);
    const got = await page.evaluate((b) => window.lens.liveReads() > b ? {
      hero: document.getElementById('heroWord').textContent, heroSide: document.getElementById('hero').dataset.read || '',
      stacked: document.getElementById('stacked').hidden ? null : document.getElementById('stackedWord').textContent, stackedSide: document.getElementById('stacked').dataset.read || '',
      models: [...document.querySelectorAll('#models > li')].map((li) => li.dataset.read || ''),
      sub: document.getElementById('heroSub').textContent,
    } : null, before);
    out.push({ file: r.file, male: !!r.Male, got });
  }
  fs.writeFileSync(path.join(dir, 'page_words.json'), JSON.stringify(out));
  const seen = out.filter((o) => o.got);
  console.log('photos', out.length, '| scored', seen.length, '| labelled men', seen.filter((o) => o.male).length, 'women', seen.filter((o) => !o.male).length);
  const tab = (name, side) => {
    const c = { 'man→male': 0, 'man→female': 0, 'man→line': 0, 'woman→female': 0, 'woman→male': 0, 'woman→line': 0 };
    for (const o of seen) { const s = side(o); c[(o.male ? 'man' : 'woman') + '→' + (s || 'line')]++; }
    console.log(name.padEnd(22), JSON.stringify(c));
  };
  tab('combined (hero word)', (o) => o.got.heroSide);
  tab('stacked read', (o) => o.got.stackedSide);
  for (let i = 0; i < 3; i++) tab('model ' + (i + 1), (o) => o.got.models[i]);
  // the words must agree with the data attribute that colours them
  const bad = seen.filter((o) => (o.got.heroSide === 'female') !== /^Female/.test(o.got.hero) || (o.got.heroSide === 'male') !== /^Male/.test(o.got.hero) || (o.got.stacked && ((o.got.stackedSide === 'female') !== /^Female/.test(o.got.stacked) || (o.got.stackedSide === 'male') !== /^Male/.test(o.got.stacked))));
  console.log('word and colour disagree on', bad.length, 'photos');
  // score signs
  const num = (t) => parseFloat(t.replace('−', '-').match(/[+\-−]?\d+$/)[0].replace('−', '-'));
  const hs = seen.map((o) => [o.male, num(o.got.hero)]);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  console.log('mean combined score: labelled men', mean(hs.filter((h) => h[0]).map((h) => h[1])).toFixed(1), '| labelled women', mean(hs.filter((h) => !h[0]).map((h) => h[1])).toFixed(1));
  await browser.close();
})();
