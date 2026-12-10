// Ears: voice activity detection (Silero v5) + speech-to-text (Moonshine tiny).
// One ONNX Runtime instance, one thread. Frames arrive straight from the audio
// worklet through a MessagePort, so the main thread never touches raw audio.
import { AutoModel, Tensor, env, pipeline } from '@huggingface/transformers';
import { MODELS, RUNTIME, THREADS, VAD } from '../config.js';

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = { ...RUNTIME.ortWasm };
env.backends.onnx.wasm.numThreads = THREADS.ears;

const FRAME_MS = (VAD.frame / VAD.sampleRate) * 1000;
const send = (msg, transfer) => self.postMessage(msg, transfer || []);
// Each worker's performance.now() starts at its own creation, so raw values are not comparable
// with the page's clock. Send absolute times (ms since epoch, sub-ms precision) instead.
const wallNow = () => performance.timeOrigin + performance.now();

let vad = null;
let stt = null;
let vadState = null;
let srTensor = null;

// Recording state (fixed buffers, allocated once).
const maxSamples = VAD.maxSpeechS * VAD.sampleRate;
const speech = new Float32Array(maxSamples + VAD.sampleRate);
let speechLen = 0;
let recording = false;
let silenceFrames = 0;
let paused = false;
const preRollFrames = Math.ceil(VAD.preRollMs / FRAME_MS);
const preRoll = []; // ring of recent frames

let queue = Promise.resolve(); // frames are processed strictly in order

function progress(stage) {
  return (p) => {
    if (p?.status === 'progress' && p.total) send({ type: 'progress', stage, loaded: p.loaded, total: p.total, file: p.file });
  };
}

// Per-frame VAD cost and backlog, reported every 10 s. If VAD is slower than 32 ms per
// frame the queue grows and every turn end is detected late: this catches that.
const vadStats = { frames: 0, ms: 0, maxMs: 0, maxBacklog: 0 };
let backlog = 0;
setInterval(() => {
  if (!vadStats.frames) return;
  send({ type: 'stats', kind: 'vad', frames: vadStats.frames, avgMs: vadStats.ms / vadStats.frames, maxMs: vadStats.maxMs, maxBacklog: vadStats.maxBacklog });
  vadStats.frames = 0; vadStats.ms = 0; vadStats.maxMs = 0; vadStats.maxBacklog = 0;
}, 10000);

async function load() {
  const t0 = performance.now();
  vad = await AutoModel.from_pretrained(MODELS.vad.id, {
    config: { model_type: 'custom' }, dtype: 'fp32', device: 'wasm', progress_callback: progress('vad'),
  });
  resetVadState();
  srTensor = new Tensor('int64', [BigInt(VAD.sampleRate)], []);
  // Warm-up so the first real turn is not slowed by lazy initialisation.
  const vadMs = performance.now() - t0;
  const p0 = await vadProb(new Float32Array(VAD.frame));
  send({ type: 'vad_ok', silenceProb: p0 });
  resetVadState();
  const t1 = performance.now();
  stt = await pipeline('automatic-speech-recognition', MODELS.stt.id, {
    dtype: MODELS.stt.dtype, device: 'wasm', progress_callback: progress('stt'),
  });
  const sttLoadMs = performance.now() - t1;
  const t2 = performance.now();
  await stt(new Float32Array(VAD.sampleRate), { max_new_tokens: 4 });
  send({ type: 'ready', ms: performance.now() - t0, detail: { vadLoadMs: vadMs, sttLoadMs, sttWarmupMs: performance.now() - t2, threads: THREADS.ears } });
}

function resetVadState() {
  vadState = new Tensor('float32', new Float32Array(2 * 1 * 128), [2, 1, 128]);
}

async function vadProb(frame) {
  const input = new Tensor('float32', frame, [1, frame.length]);
  const { output, stateN } = await vad({ input, sr: srTensor, state: vadState });
  vadState = stateN;
  return output.data[0];
}

async function onFrame(frame) {
  if (!vad || paused) return;
  const tv = performance.now();
  const p = await vadProb(frame);
  const dv = performance.now() - tv;
  vadStats.frames++; vadStats.ms += dv; vadStats.maxMs = Math.max(vadStats.maxMs, dv);

  if (!recording) {
    preRoll.push(frame);
    if (preRoll.length > preRollFrames) preRoll.shift();
    if (p >= VAD.enterProb) {
      recording = true;
      silenceFrames = 0;
      speechLen = 0;
      for (const f of preRoll) append(f);
      preRoll.length = 0;
      send({ type: 'speech_start', t: wallNow() });
    }
    return;
  }

  append(frame);
  silenceFrames = p < VAD.exitProb ? silenceFrames + 1 : 0;
  const silentMs = silenceFrames * FRAME_MS;
  if (silentMs >= VAD.endSilenceMs || speechLen >= maxSamples) await endTurn(silentMs);
}

function append(frame) {
  if (speechLen + frame.length <= speech.length) {
    speech.set(frame, speechLen);
    speechLen += frame.length;
  }
}

async function endTurn(silentMs) {
  recording = false;
  const tEnd = wallNow(); // the moment we decided the user finished (wall clock)
  // Drop most of the trailing silence, keep a little padding.
  const trailing = Math.max(0, Math.floor(((silentMs - 120) / 1000) * VAD.sampleRate));
  const len = Math.max(0, speechLen - trailing);
  const voicedMs = (len / VAD.sampleRate) * 1000 - VAD.preRollMs;
  silenceFrames = 0;
  resetVadState();
  if (voicedMs < VAD.minSpeechMs) { send({ type: 'speech_discarded', voicedMs }); return; }

  const audio = speech.slice(0, len);
  send({ type: 'speech_end', tEnd, audioMs: (len / VAD.sampleRate) * 1000, silenceWaitMs: silentMs, backlog });
  const { text, ms } = await transcribe(audio);
  send({ type: 'transcript', text, sttMs: wallNow() - tEnd, sttRunMs: ms, audioMs: (len / VAD.sampleRate) * 1000, tEnd });
}

async function transcribe(audio) {
  const t = performance.now();
  // Moonshine produces about 6 tokens per second of speech; cap generation to stop runaway output.
  const maxTokens = Math.ceil((audio.length / VAD.sampleRate) * 6.5) + 6;
  const out = await stt(audio, { max_new_tokens: maxTokens });
  const text = ((Array.isArray(out) ? out[0]?.text : out?.text) || '').trim();
  return { text, ms: performance.now() - t };
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    m.port.onmessage = (ev) => {
      const f = ev.data;
      backlog++;
      vadStats.maxBacklog = Math.max(vadStats.maxBacklog, backlog);
      queue = queue.then(() => onFrame(f)).catch((err) => send({ type: 'error', message: String(err?.message || err) })).finally(() => { backlog--; });
    };
    load().catch((err) => send({ type: 'error', stage: 'load', message: String(err?.message || err) }));
  } else if (m.type === 'pause') {
    paused = true; recording = false; speechLen = 0; preRoll.length = 0; resetVadState();
  } else if (m.type === 'resume') {
    paused = false;
  } else if (m.type === 'transcribe') {
    // Self-test: transcribe a given 16 kHz clip directly (no microphone).
    transcribe(m.audio).then(({ text, ms }) => send({ type: 'transcribed', id: m.id, text, ms, audioMs: (m.audio.length / VAD.sampleRate) * 1000 }))
      .catch((err) => send({ type: 'transcribed', id: m.id, error: String(err?.message || err) }));
  } else if (m.type === 'config') {
    Object.assign(VAD, m.vad || {});
  }
};
