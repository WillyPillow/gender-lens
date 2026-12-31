// Every request the page makes over a session of camera, photo and analysis.
//
//   python serve.py &                         (or any static server on the web/ folder)
//   node tools/audit/network.js 8000 photo.jpg [camera.y4m]
//
// Give it a photo with a face in it. With a .y4m or .mjpeg clip of a face as the third argument the
// camera path is exercised too (Chromium plays the clip as its camera); without one it is skipped.
// The face tracker's logger, before it was switched off, sent its report once a minute and when
// the page closed, so the session is held open past two of those. Expect: "to anywhere else: none".
const { chromium } = require('playwright');
const port = process.argv[2] || '8000', photo = process.argv[3], clip = process.argv[4];
if (!photo) { console.error('usage: node tools/audit/network.js <port> <photo with a face> [camera clip .y4m]'); process.exit(2); }
(async () => {
  const browser = await chromium.launch({ args: clip ? ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', `--use-file-for-fake-video-capture=${clip}`] : [] });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, permissions: ['camera'] });
  const page = await ctx.newPage();
  const outside = [], errors = [], csp = [];
  let local = 0;
  ctx.on('request', (r) => { const u = new URL(r.url()); if (u.protocol === 'blob:' || u.protocol === 'data:') return; if (u.hostname === '127.0.0.1') { local++; return; } outside.push(`${r.method()} ${u.origin}${u.pathname} body=${(r.postData() || '').length}B`); });
  page.on('websocket', (w) => outside.push('websocket ' + w.url()));
  page.on('pageerror', (e) => errors.push('uncaught ' + e.message.slice(0, 150)));
  page.on('console', (m) => { const t = m.text(); if (/Content Security Policy/i.test(t)) csp.push(t.slice(0, 220)); else if (m.type() === 'error') errors.push(t.slice(0, 150)); });
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${port}/`); await page.evaluate(() => window.lens.ready);
  console.log('port', port, '| policy header:', !!(await (await page.request.get(`http://127.0.0.1:${port}/`)).headers()['content-security-policy']), '| threads available:', await page.evaluate(() => crossOriginIsolated), '| engine:', await page.evaluate(() => window.lens.engineMode()));
  if (clip) {
    await page.click('#btnCamera');
    await page.waitForFunction(() => window.lens.liveReads() > 3, null, { timeout: 180000 });
    await page.evaluate(() => window.lens.explain());
    await page.click('#cams .cam:nth-child(1) .seg button:last-child');
    await page.click('#btnCamera');
  }
  await page.setInputFiles('#file', photo);
  await page.waitForFunction(() => !document.getElementById('stacked').hidden, null, { timeout: 180000 });
  if (!clip) { await page.evaluate(() => window.lens.explain()); await page.click('#cams .cam:nth-child(1) .seg button:last-child'); }
  const fonts = await page.evaluate(async () => { await document.fonts.ready; return [...document.fonts].filter((f) => f.status === 'loaded').map((f) => f.family.replace(/"/g, '')).filter((v, i, a) => a.indexOf(v) === i); });
  // the tracker's logger flushes once a minute and on close: stay past two of those
  const wait = Math.max(0, 135000 - (Date.now() - t0)); await page.waitForTimeout(wait);
  await page.close({ runBeforeUnload: true });
  await new Promise((r) => setTimeout(r, 1500));
  console.log('  session', Math.round((Date.now() - t0) / 1000), 's | requests to this server:', local, '| to anywhere else:', outside.length ? '\n    ' + outside.join('\n    ') : 'none');
  console.log('  fonts in use:', fonts.join(', '), '| blocked by the policy:', csp.length ? '\n    ' + csp.join('\n    ') : 'nothing', '| errors:', JSON.stringify(errors));
  await browser.close();
})();
