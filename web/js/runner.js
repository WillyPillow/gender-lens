// A worker with an ONNX Runtime of its own, for the models the engine gives it a copy of.
// Runners work at the same time, on different cores. A model's input in, its outputs out: every
// other step of a frame stays in engine.js, so a model gives the same numbers wherever it runs.

let ort = null;
const sessions = {};

const ops = {
  hello: async () => ({}),
  async init({ ortUrl, wasm, threads }) {
    ort = await import(ortUrl);
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmBinary = wasm;
    return {};
  },
  async load({ id, bytes }) {
    sessions[id] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return {};
  },
  // x: the input as the engine laid it out, 3 x S x S floats
  async run({ id, x, S }) {
    const out = await sessions[id].run({ input: new ort.Tensor('float32', x, [1, 3, S, S]) });
    const r = { margin: out.margin.data[0], cam: Float32Array.from(out.cam.data) };
    if (out.embedding) r.embedding = Float32Array.from(out.embedding.data);
    return r;
  },
};

self.onmessage = async ({ data: { n, op, args } }) => {
  try {
    const result = await ops[op](args || {});
    self.postMessage({ n, result }, [result.cam, result.embedding].filter(Boolean).map((a) => a.buffer));
  } catch (err) {
    self.postMessage({ n, error: String((err && err.message) || err) });
  }
};
