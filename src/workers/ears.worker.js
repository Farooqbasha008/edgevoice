// Ears: voice activity detection (Silero v5) + speech-to-text (Whisper base.en or Moonshine).
// One ONNX Runtime instance. STT borrows the brain's threads: it only runs after you stop
// talking, when the brain is idle. Frames arrive straight from the audio
// worklet through a MessagePort, so the main thread never touches raw audio.
import { AutoModel, Tensor, env, pipeline } from '@huggingface/transformers';
import { MODELS, RUNTIME, THREADS, VAD } from '../config.js';

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = { ...RUNTIME.ortWasm };
env.backends.onnx.wasm.numThreads = THREADS.stt;

const FRAME_MS = (VAD.frame / VAD.sampleRate) * 1000;
const send = (msg, transfer) => self.postMessage(msg, transfer || []);
// Each worker's performance.now() starts at its own creation, so raw values are not comparable
// with the page's clock. Send absolute times (ms since epoch, sub-ms precision) instead.
const wallNow = () => performance.timeOrigin + performance.now();

let vad = null;
let stt = null;
let earsModel = MODELS.ears[0];
let lastAudio = null;             // the last utterance, raw, kept for the ears comparison
const extra = new Map();          // other speech models, loaded only for the comparison
let vadState = null;
let srTensor = null;

// Recording state (fixed buffers, allocated once).
const maxSamples = VAD.maxSpeechS * VAD.sampleRate;
const speech = new Float32Array(maxSamples + VAD.sampleRate);
let speechLen = 0;
let recording = false;
let silenceFrames = 0;
let voicedFrames = 0; // frames the VAD scored as speech in the current recording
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
  stt = await loadPipe(earsModel, progress('stt'));
  const sttLoadMs = performance.now() - t1;
  const t2 = performance.now();
  await stt(new Float32Array(VAD.sampleRate), { max_new_tokens: 4 }); // 16000 samples: a multiple of 80
  send({ type: 'ready', ms: performance.now() - t0, detail: { model: earsModel.key, vadLoadMs: vadMs, sttLoadMs, sttWarmupMs: performance.now() - t2, threads: THREADS.stt } });
}

function loadPipe(model, onProgress) {
  return pipeline('automatic-speech-recognition', model.id, {
    dtype: model.dtype, device: 'wasm', progress_callback: onProgress,
    ...(model.revision ? { revision: model.revision } : {}),
  });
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
      voicedFrames = 1;
      speechLen = 0;
      for (const f of preRoll) append(f);
      preRoll.length = 0;
      send({ type: 'speech_start', t: wallNow() });
    }
    return;
  }

  append(frame);
  if (p >= VAD.enterProb) voicedFrames++;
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
  if (voicedMs < VAD.minSpeechMs) { send({ type: 'speech_discarded', voicedMs, reason: 'short' }); return; }
  // Noise gate: speech recognisers invent sentences from background noise ("How do we get
  // there?" from a -51 dB clip in the logs), so a clip must be loud enough and mostly speech.
  const speechMs = voicedFrames * FRAME_MS;
  const rmsDb = levelDb(speech, len);
  if (speechMs < VAD.minVoicedMs || rmsDb < VAD.minRmsDb) {
    send({ type: 'speech_discarded', voicedMs, speechMs, rmsDb, reason: rmsDb < VAD.minRmsDb ? 'too quiet' : 'little speech' });
    return;
  }

  const audio = speech.slice(0, len);
  lastAudio = audio.slice();
  send({ type: 'speech_end', tEnd, audioMs: (len / VAD.sampleRate) * 1000, silenceWaitMs: silentMs, backlog });
  const { text, ms, level } = await transcribe(audio);
  send({ type: 'transcript', text, sttMs: wallNow() - tEnd, sttRunMs: ms, audioMs: (len / VAD.sampleRate) * 1000, tEnd, level });
}

function levelDb(buf, n) {
  let mean = 0, sq = 0;
  for (let i = 0; i < n; i++) mean += buf[i];
  mean /= n || 1;
  for (let i = 0; i < n; i++) { const v = buf[i] - mean; sq += v * v; }
  return Math.round(20 * Math.log10(Math.max(Math.sqrt(sq / (n || 1)), 1e-6)) * 10) / 10;
}

/**
 * Condition the clip like a hardware front end before recognition: remove DC offset and bring
 * speech to a steady level (about -20 dBFS RMS), never past the peak limit or 10x gain.
 * Models are trained on level-normalised audio; a quiet laptop mic is far below that.
 */
function condition(audio) {
  let mean = 0;
  for (let i = 0; i < audio.length; i++) mean += audio[i];
  mean /= audio.length || 1;
  let sq = 0, peak = 0, clipped = 0;
  for (let i = 0; i < audio.length; i++) {
    const v = audio[i] - mean;
    audio[i] = v;
    sq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (a > 0.98) clipped++;
  }
  const rms = Math.sqrt(sq / (audio.length || 1));
  const gain = Math.min(10, 0.1 / Math.max(rms, 1e-6), 0.95 / Math.max(peak, 1e-6));
  for (let i = 0; i < audio.length; i++) audio[i] *= gain;
  const db = (x) => Math.round(20 * Math.log10(Math.max(x, 1e-6)) * 10) / 10;
  return { rmsDb: db(rms), peakDb: db(peak), clipPct: Math.round((clipped / (audio.length || 1)) * 1e4) / 100, gain: Math.round(gain * 100) / 100 };
}

async function transcribe(audio, pipe = stt, model = earsModel) {
  const t = performance.now();
  const level = condition(audio);
  // Moonshine v2's frontend works on 5 ms frames (80 samples) and fails on a partial frame.
  if (model.kind === 'moonshine2' && audio.length % 80) {
    const padded = new Float32Array(audio.length + (80 - (audio.length % 80)));
    padded.set(audio);
    audio = padded;
  }
  // Cap generation to stop runaway output (~3 words/s of speech, ~1.5 tokens per word).
  const maxTokens = Math.ceil((audio.length / VAD.sampleRate) * 7) + 8;
  const out = await pipe(audio, { max_new_tokens: maxTokens });
  let text = ((Array.isArray(out) ? out[0]?.text : out?.text) || '').trim();
  // Whisper marks non-speech as [BLANK_AUDIO], (music), etc.: treat as nothing heard.
  text = text.replace(/\[[^\]]*\]|\([^)]*\)/g, '').replace(/\s+/g, ' ').trim();
  return { text, ms: performance.now() - t, level };
}

async function compare(keys) {
  const out = [];
  if (!lastAudio) return out;
  for (const key of keys) {
    const model = MODELS.ears.find((x) => x.key === key);
    if (!model || model.key === earsModel.key) continue;
    let loadMs = 0;
    if (!extra.has(key)) {
      const t0 = performance.now();
      extra.set(key, await loadPipe(model, progress(`cmp-${key}`)));
      loadMs = performance.now() - t0;
    }
    const { text, ms } = await transcribe(lastAudio.slice(), extra.get(key), model);
    out.push({ key, text, ms, loadMs });
  }
  return out;
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    earsModel = MODELS.ears.find((x) => x.key === m.model) || MODELS.ears[0];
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
    const audioMs = (m.audio.length / VAD.sampleRate) * 1000;
    transcribe(m.audio).then(({ text, ms, level }) => send({ type: 'transcribed', id: m.id, text, ms, audioMs, level }))
      .catch((err) => send({ type: 'transcribed', id: m.id, error: String(err?.message || err) }));
  } else if (m.type === 'compare') {
    // Ears comparison: run the same recording through the other speech models.
    compare(m.keys).then((results) => send({ type: 'compared', id: m.id, results }))
      .catch((err) => send({ type: 'compared', id: m.id, error: String(err?.message || err) }));
  } else if (m.type === 'compare_done') {
    // Free the extra models (tens of MB each) as soon as the comparison ends.
    for (const p of extra.values()) p.dispose?.().catch?.(() => {});
    extra.clear();
  } else if (m.type === 'config') {
    Object.assign(VAD, m.vad || {});
  }
};
