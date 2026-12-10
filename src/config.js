// Every tunable number lives here, like a firmware config header.

const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 2;
const isolated = typeof self !== 'undefined' && self.crossOriginIsolated === true;

// Fixed core budget (RTOS-style task partition). Ears and voice get one thread each;
// the brain gets what is left, capped at 4. Without isolation, WebAssembly is single-threaded.
export const THREADS = {
  ears: 1,
  voice: 1,
  brain: isolated ? Math.max(1, Math.min(4, cores - 2)) : 1,
};

export const RUNTIME = {
  ortWasm: {
    mjs: new URL('/runtime/ort/ort-wasm-simd-threaded.mjs', location.href).href,
    wasm: new URL('/runtime/ort/ort-wasm-simd-threaded.wasm', location.href).href,
  },
  wllamaWasm: new URL('/runtime/wllama/wllama.wasm', location.href).href,
};

export const MODELS = {
  vad: { id: 'onnx-community/silero-vad', approxMB: 2 },
  stt: { id: 'onnx-community/moonshine-tiny-ONNX', dtype: 'q8', approxMB: 28 },
  // tiny-voca-english: 4.5M params, source-filter synthesizer (no neural vocoder), ~300x real time.
  // Voice 0 = a000, the "assistant" female voice (best UTMOS 4.55). 1 = am6, assistant male.
  tts: { repo: 'oddadmix/tiny-voca-english', model: 'onnx/model.onnx', voice: 0, speed: 1.0, approxMB: 27 },
  // Progressive brain: start with the small model so the app is usable fast, then upgrade in the
  // background when this device is fast enough (decided from measured decode speed).
  // QAD = quantization-aware distilled: 4-bit weights trained to lose less quality.
  brains: [
    { key: 'lfm230', label: 'LFM2.5 230M', repo: 'LiquidAI/LFM2.5-230M-GGUF', file: 'LFM2.5-230M-QAD-Q4_0.gguf', approxMB: 149 },
    { key: 'lfm350', label: 'LFM2.5 350M', repo: 'LiquidAI/LFM2.5-350M-GGUF', file: 'LFM2.5-350M-QAD-Q4_0.gguf', approxMB: 219 },
  ],
};

// Turn detection, in the units the ears worker uses (16 kHz, 512-sample frames = 32 ms).
export const VAD = {
  sampleRate: 16000,
  frame: 512,
  enterProb: 0.5,     // speech starts above this
  exitProb: 0.25,     // counts as silence below this
  endSilenceMs: 550,  // silence that ends a turn
  preRollMs: 240,     // audio kept from before speech started
  minSpeechMs: 250,   // shorter bursts are ignored (coughs, clicks)
  maxSpeechS: 20,     // force a turn end after this long
};

// Brain modes shown in the picker. 'auto' = start small, upgrade when the device allows.
export const BRAIN_MODES = [
  { key: 'auto', label: 'Auto: start small, upgrade if fast enough (149 MB, then +219 MB)', start: 'lfm230', upgrade: 'lfm350' },
  { key: 'lfm230', label: 'Small only: LFM2.5 230M (149 MB)', start: 'lfm230' },
  { key: 'lfm350', label: 'Better only: LFM2.5 350M (219 MB)', start: 'lfm350' },
];

// Upgrade rule (first principles): the bigger model reads ~1.5x the bytes per token, so it decodes
// ~1.5x slower. Speech consumes ~3-4 tokens/s; keep 2x headroom for the voice and ears.
export const UPGRADE = { minSmallTokPerSec: 12, minMemGB: 4, idleMs: 4000 };

export const BRAIN = {
  ctx: 2048,
  maxReplyTokens: 60,
  maxSentences: 2,        // hard stop: a spoken reply is at most two sentences
  temperature: 0.3,      // Liquid recommends low temperature for LFM2.5
  // Anti-looping. Tiny models fall into repeating the same clause; penalise recent tokens.
  sampling: { top_k: 40, top_p: 0.9, min_p: 0.05, penalty_repeat: 1.1, penalty_last_n: 128, penalty_freq: 0.2, penalty_present: 0.1 },
  keepTurns: 6, // user+assistant pairs kept in context
  persona:
    'You are Nova, a friendly voice assistant that runs entirely on this computer. ' +
    'Reply in one or two short spoken sentences. Never use lists, markdown, emojis or headings, ' +
    'because your words are read aloud. Be warm and natural, and ask a short follow-up question when it helps.',
};

export const VOICE = {
  firstClauseMinChars: 12, // speak the first clause as early as possible
  clauseMinChars: 40,      // later clauses can be longer
  echoTailMs: 350,         // keep the mic closed this long after the agent stops talking
};
