// Turns the raw landmarks and region tones that tools/measure_extras.js stored into the named
// measurements and the head pose, with the page's own code (web/js/measures.js).
//
//   node tools/derive_measures.js <measurements.jsonl> > <derived.json>
import fs from 'node:fs';
import { geometry, pose, tones } from '../web/js/measures.js';
import { REGIONS } from '../web/js/regions.js';

const index = Object.fromEntries(REGIONS.map((r, i) => [r.id, i]));
const out = {};
for (const line of fs.readFileSync(process.argv[2], 'utf8').split('\n')) {
  if (!line) continue;
  const r = JSON.parse(line);
  if (!r.margins) continue;
  const pts = Float32Array.from(r.points3);
  out[r.file] = { measures: { ...geometry(pts), ...tones(r.tones, index) }, pose: pose(pts) };
}
process.stdout.write(JSON.stringify(out));
