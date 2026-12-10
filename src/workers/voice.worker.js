// Voice: Kitten TTS nano on ONNX Runtime, pinned to one thread.
// We build the ONNX session ourselves so the library cannot grab every core.
import * as ort from 'onnxruntime-web';
import { KittenTTS, loadNpz } from 'kitten-tts-js';
import { MODELS, RUNTIME, THREADS } from '../config.js';

ort.env.wasm.wasmPaths = { ...RUNTIME.ortWasm };
ort.env.wasm.numThreads = THREADS.voice;

const send = (msg, transfer) => self.postMessage(msg, transfer || []);
let tts = null;
let jobs = Promise.resolve();
let generation = 0; // bumped on cancel, so stale jobs are dropped

// Our own downloader: Cache API (works offline on later visits) with byte-level progress.
// The library's downloader only accepts its own list of repo names.
const CACHE = 'edgevoice-voice-v1';
const loaded = {};
const totals = {};

async function fetchFile(repo, file) {
  const url = `https://huggingface.co/${repo}/resolve/main/${file}`;
  const cache = typeof caches !== 'undefined' ? await caches.open(CACHE) : null;
  const hit = await cache?.match(url);
  if (hit) return hit.arrayBuffer();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  totals[file] = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    loaded[file] = n;
    report();
  }
  const buf = new Uint8Array(n);
  let off = 0;
  for (const p of parts) { buf.set(p, off); off += p.length; }
  await cache?.put(url, new Response(buf)).catch(() => {}); // quota errors are not fatal
  return buf.buffer;
}

function report() {
  const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
  send({ type: 'progress', stage: 'tts', loaded: sum(loaded), total: sum(totals) });
}

async function load() {
  const t0 = performance.now();
  const repo = MODELS.tts.id;
  const config = JSON.parse(new TextDecoder().decode(await fetchFile(repo, 'config.json')));
  const [modelBuffer, voicesBuffer] = await Promise.all([
    fetchFile(repo, config.model_file),
    fetchFile(repo, config.voices || 'voices.npz'),
  ]);
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuffer), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const voices = await loadNpz(voicesBuffer);
  tts = new KittenTTS(session, voices, config);
  await synth('Ready.'); // warm-up: compiles kernels and loads the phonemizer
  send({ type: 'ready', ms: performance.now() - t0, sampleRate: tts.sampleRate, voices: tts.list_voices() });
}

async function synth(text) {
  const audio = await tts.generate(text, { voice: MODELS.tts.voice, speed: 1.05 });
  return audio.data; // RawAudio: mono Float32Array at tts.sampleRate
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    load().catch((err) => send({ type: 'error', stage: 'load', message: String(err?.message || err) }));
  } else if (m.type === 'speak') {
    const gen = generation;
    jobs = jobs.then(async () => {
      if (gen !== generation || !tts) return;
      const t0 = performance.now();
      const samples = await synth(m.text);
      if (gen !== generation) return;
      const pcm = samples instanceof Float32Array ? samples : Float32Array.from(samples);
      send({ type: 'audio', id: m.id, turn: m.turn, pcm, sampleRate: tts.sampleRate, synthMs: performance.now() - t0, text: m.text }, [pcm.buffer]);
    }).catch((err) => send({ type: 'error', stage: 'speak', message: String(err?.message || err) }));
  } else if (m.type === 'cancel') {
    generation++;
  }
};
