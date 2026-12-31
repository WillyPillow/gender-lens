// Runs the engine off the main thread so the camera preview stays smooth.
import { createEngine } from './engine.js';

const engine = createEngine({ baseUrl: new URL('..', import.meta.url).href });

function transferables(value) {
  const list = [];
  if (value && typeof value === 'object') {
    for (const v of Object.values(value)) {
      if (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) list.push(v);
    }
  }
  return list;
}

self.onmessage = async ({ data: { id, method, args } }) => {
  try {
    const result = await engine[method](args, (event) => self.postMessage({ id, event }, transferables(event)));
    self.postMessage({ id, result }, transferables(result));
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err), cancelled: !!err && err.name === 'Cancelled' });
  }
};
