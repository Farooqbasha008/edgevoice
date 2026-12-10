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
// Speech-to-text runs only after you stop talking, while the brain is idle (half-duplex),
// so it can borrow the brain's cores for that moment.
THREADS.stt = THREADS.brain;

export const RUNTIME = {
  ortWasm: {
    mjs: new URL('/runtime/ort/ort-wasm-simd-threaded.mjs', location.href).href,
    wasm: new URL('/runtime/ort/ort-wasm-simd-threaded.wasm', location.href).href,
  },
  wllamaWasm: new URL('/runtime/wllama/wllama.wasm', location.href).href,
};

export const MODELS = {
  vad: { id: 'onnx-community/silero-vad', approxMB: 2 },
  // Speech-to-text choices (first = default).
  // Moonshine v2 Small: 7.8% average word error on the Open ASR benchmarks (Whisper base: ~10%),
  // and its cost grows with the length of what you said instead of Whisper's fixed 30 s window,
  // so short commands transcribe in a fraction of a second. ONNX export by Workmind, validated
  // token-for-token against the reference and pinned to an exact revision (transformers.js
  // 4.3.2 reads the file list from 'main' but loads the weights from the pinned revision).
  ears: [
    { key: 'moonshine-v2-small', label: 'Moonshine v2 Small (166 MB, fast and accurate)', id: 'Workmind/moonshine-streaming-small-ONNX', revision: 'bfd8beba2893ce694f67ce7c7424843ba3ae91eb', dtype: 'q8', approxMB: 166, kind: 'moonshine2' },
    { key: 'whisper-base', label: 'Whisper base.en (77 MB, slower)', id: 'onnx-community/whisper-base.en', dtype: 'q8', approxMB: 77, kind: 'whisper' },
    { key: 'moonshine-base', label: 'Moonshine v1 base (63 MB)', id: 'onnx-community/moonshine-base-ONNX', dtype: 'q8', approxMB: 63, kind: 'moonshine' },
  ],

  // tiny-voca-english: 4.5M params, source-filter synthesizer (no neural vocoder), ~300x real time.
  // Voice 0 = a000, the "assistant" female voice (best UTMOS 4.55). 1 = am6, assistant male.
  tts: { repo: 'oddadmix/tiny-voca-english', model: 'onnx/model.onnx', voice: 0, speed: 1.0, approxMB: 27 },
  // One small brain: LFM2.5-230M, quantization-aware 4-bit (149 MB).
  brain: { key: 'lfm230', label: 'LFM2.5 230M', repo: 'LiquidAI/LFM2.5-230M-GGUF', file: 'LFM2.5-230M-QAD-Q4_0.gguf', approxMB: 149 },
};

// Turn detection, in the units the ears worker uses (16 kHz, 512-sample frames = 32 ms).
export const VAD = {
  sampleRate: 16000,
  frame: 512,
  enterProb: 0.5,     // speech starts above this
  exitProb: 0.25,     // counts as silence below this
  endSilenceMs: 550,  // silence that ends a turn
  preRollMs: 240,     // audio kept from before speech started
  minSpeechMs: 250,
  minVoicedMs: 200,   // frames the VAD actually called speech; fewer = a click or a cough
  minRmsDb: -48,      // quieter than this is background noise, not someone talking to Nova   // shorter bursts are ignored (coughs, clicks)
  maxSpeechS: 20,     // force a turn end after this long
};

export const BRAIN = {
  ctx: 2048,
  maxReplyTokens: 60,
  maxSentences: 2,        // hard stop: a spoken reply is at most two sentences
  temperature: 0.2,      // Liquid recommends 0.1 for LFM2.5; a little higher sounds less flat
  // Liquid's recommended sampling (top_k 50, repetition penalty 1.05). Frequency/presence
  // penalties are off: they push the model away from exact tool names and argument syntax.
  sampling: { top_k: 50, top_p: 0.95, min_p: 0.05, penalty_repeat: 1.05, penalty_last_n: 64 },
  keepTurns: 6, // user+assistant pairs kept in context
};

export const VOICE = {
  firstClauseMinChars: 12, // speak the first clause as early as possible
  clauseMinChars: 40,      // later clauses can be longer
  echoTailMs: 700,         // keep the mic closed this long after the agent stops talking
};
