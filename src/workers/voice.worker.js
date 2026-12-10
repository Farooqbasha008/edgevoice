// Voice: tiny-voca-english (4.5M params) on ONNX Runtime, one thread.
// Every clause reports its own timing so telemetry can see exactly where time goes.
import * as ort from 'onnxruntime-web';
import { MODELS, RUNTIME, THREADS } from '../config.js';
import { fetchCached, hfUrl } from '../net.js';
import { PHONEMIZER_FILES, createPhonemizer, phonemize, synthesize } from '../tts/tinyvoca.js';

ort.env.wasm.wasmPaths = { ...RUNTIME.ortWasm };
ort.env.wasm.numThreads = THREADS.voice;

const send = (msg, transfer) => self.postMessage(msg, transfer || []);
const SAMPLE_RATE = 24000;
let session = null;
let phonemizer = null;
let jobs = Promise.resolve();
let generation = 0;

async function load() {
  const t0 = performance.now();
  const { repo, model } = MODELS.tts;
  const progress = {};
  const files = [model, ...PHONEMIZER_FILES.map((f) => `phonemizer/${f}`)];
  const report = () => {
    const loaded = Object.values(progress).reduce((a, p) => a + p[0], 0);
    const total = Object.values(progress).reduce((a, p) => a + p[1], 0);
    send({ type: 'progress', stage: 'tts', loaded, total });
  };
  const got = await Promise.all(files.map((f) => fetchCached(hfUrl(repo, f), { onBytes: (l, t) => { progress[f] = [l, t]; report(); } })));
  const downloads = got.map((g) => g.info);
  const byName = Object.fromEntries(files.map((f, i) => [f.replace('phonemizer/', ''), got[i].buffer]));

  const tP = performance.now();
  const built = await createPhonemizer(byName);
  phonemizer = built.phonemizer;
  const phonemizerInitMs = performance.now() - tP;
  for (const w of built.warnings) send({ type: 'warning', where: 'phonemizer', message: w });

  const tS = performance.now();
  session = await ort.InferenceSession.create(new Uint8Array(byName[model]), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const sessionInitMs = performance.now() - tS;

  const warm = await speak('Ready.', true);
  send({
    type: 'ready', ms: performance.now() - t0, sampleRate: SAMPLE_RATE,
    detail: { downloads, phonemizerInitMs, lexiconWords: built.lexiconWords, sessionInitMs, warmup: warm.stats, threads: THREADS.voice },
  });
}

/** Phonemize + synthesize one clause, with a timing breakdown. */
async function speak(text, quiet = false) {
  const t0 = performance.now();
  const parts = phonemize(phonemizer, text);
  const phonemizeMs = performance.now() - t0;
  const t1 = performance.now();
  const chunks = [];
  let phonemes = 0;
  const unknown = [];
  for (const p of parts) {
    phonemes += p.ids.length;
    if (p.unknown?.length) unknown.push(...p.unknown);
    chunks.push(await synthesize(ort, session, p, { voice: MODELS.tts.voice, speed: MODELS.tts.speed }));
  }
  const inferMs = performance.now() - t1;
  const length = chunks.reduce((a, c) => a + c.length, 0);
  const pcm = new Float32Array(length);
  let off = 0;
  for (const c of chunks) { pcm.set(c, off); off += c.length; }
  // Voices differ in loudness: bring every clause to the same peak, but never boost noise much.
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) peak = Math.max(peak, Math.abs(pcm[i]));
  const gain = peak > 0 ? Math.min(0.85 / peak, 4) : 1;
  if (gain !== 1) for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
  const audioMs = (pcm.length / SAMPLE_RATE) * 1000;
  return {
    pcm,
    stats: { chars: text.length, phonemes, pieces: parts.length, phonemizeMs, inferMs, audioMs, rtf: (phonemizeMs + inferMs) / Math.max(audioMs, 1), unknown: quiet ? undefined : unknown },
  };
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    load().catch((err) => send({ type: 'error', stage: 'load', message: String(err?.message || err), stack: err?.stack }));
  } else if (m.type === 'speak') {
    const gen = generation;
    const queuedAt = performance.now();
    jobs = jobs.then(async () => {
      if (gen !== generation || !session) return;
      const waitedMs = performance.now() - queuedAt;
      const { pcm, stats } = await speak(m.text);
      if (gen !== generation) return;
      send({ type: 'audio', id: m.id, turn: m.turn, pcm, sampleRate: SAMPLE_RATE, text: m.text, stats: { ...stats, waitedMs } }, [pcm.buffer]);
    }).catch((err) => send({ type: 'error', stage: 'speak', message: String(err?.message || err), stack: err?.stack, id: m.id, turn: m.turn }));
  } else if (m.type === 'cancel') {
    generation++;
  }
};
