// Brain: a tiny GGUF language model on llama.cpp (WebAssembly, CPU) via wllama.
// wllama runs inference in its own worker, so this module only orchestrates.
import { Wllama } from '@wllama/wllama';
import { BRAIN, MODELS, RUNTIME, THREADS } from './config.js';

// One loaded model: a wllama instance plus its metadata. Kept separate from the Brain so a
// better model can be loaded in the background and swapped in between turns.
async function loadEngine(model, onProgress) {
  const llm = new Wllama({ default: RUNTIME.wllamaWasm }, { suppressNativeLog: true, allowOffline: true });
  const t0 = performance.now();
  // Direct file URL: no Hugging Face API lookup, so a cached model also loads offline.
  await llm.loadModelFromUrl(`https://huggingface.co/${model.repo}/resolve/main/${model.file}`, {
    n_threads: THREADS.brain,
    n_ctx: BRAIN.ctx,
    n_batch: 256,
    n_gpu_layers: 0,
    useCache: true,
    progressCallback: ({ loaded, total }) => onProgress?.(loaded, total),
  });
  const loadMs = performance.now() - t0;
  return { llm, model, loadMs, threads: llm.isMultithread() ? llm.getNumThreads() : 1 };
}

export class Brain {
  constructor() {
    this.llm = null;
    this.history = [];
    this.model = null;
    this.lastStats = null;
    this.upgrading = null;
  }

  /** Load the first model, prime the persona, and measure decode speed (used to decide upgrades). */
  async load(modelKey, onProgress) {
    const model = MODELS.brains.find((m) => m.key === modelKey) || MODELS.brains[0];
    const e = await loadEngine(model, onProgress);
    this._use(e);
    const bench = await this._prime();
    return { ms: e.loadMs, threads: this.threads, model: model.label, key: model.key, sizeMB: model.approxMB, ...bench };
  }

  _use(e) {
    this.llm = e.llm;
    this.model = e.model;
    this.threads = e.threads;
  }

  /**
   * Prime the persona into the KV cache (so turn one only reads the user's words) and run a
   * short timed generation: decode speed on this device decides whether a bigger brain fits.
   */
  async _prime() {
    const t0 = performance.now();
    let timings = null;
    await this.llm.createChatCompletion({
      messages: [{ role: 'system', content: this._system() }, { role: 'user', content: 'Say hello in one short sentence.' }],
      temperature: 0, max_tokens: 16, cache_prompt: true, stream: true,
      onData: (c) => { if (c.timings) timings = c.timings; },
    });
    return {
      primeMs: performance.now() - t0,
      benchTokPerSec: timings?.predicted_per_second ?? null,
      benchPromptTokPerSec: timings?.prompt_per_second ?? null,
    };
  }

  /**
   * Download and initialise another model in the background (the current one keeps serving),
   * then swap it in. Call swapIfReady() between turns only.
   */
  prepareUpgrade(modelKey, onProgress) {
    if (this.upgrading) return this.upgrading;
    const model = MODELS.brains.find((m) => m.key === modelKey);
    this.upgrading = loadEngine(model, onProgress).then((e) => { this.pending = e; return e; });
    return this.upgrading;
  }

  /** Swap to the prepared model, if any. Returns info about the swap, or null. */
  async swapIfReady() {
    if (!this.pending) return null;
    const old = this.llm;
    const from = this.model.key;
    this._use(this.pending);
    this.pending = null;
    const bench = await this._prime();
    old.exit().catch(() => {});
    return { from, to: this.model.key, label: this.model.label, threads: this.threads, ...bench };
  }

  /** Record a turn answered without the model (instant layer), so the context stays coherent. */
  remember(userText, reply) {
    this.history.push({ role: 'user', content: userText }, { role: 'assistant', content: reply });
  }

  lastReply() {
    return [...this.history].reverse().find((m) => m.role === 'assistant')?.content || '';
  }

  _system() {
    const now = new Date();
    return `${BRAIN.persona} Today is ${now.toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' })}.`;
  }

  _messages(userText) {
    const keep = this.history.slice(-BRAIN.keepTurns * 2);
    return [{ role: 'system', content: this._system() }, ...keep, { role: 'user', content: userText }];
  }

  async _run(messages, extra = {}) {
    return this.llm.createChatCompletion({ messages, temperature: BRAIN.temperature, cache_prompt: true, ...extra });
  }

  /**
   * Stream a reply. onText(delta) fires for every token piece.
   * Resolves with the full text and timing stats; abort via the signal for barge-in.
   *
   * Guards against the two failure modes seen in the logs:
   *  - rambling: generation stops after BRAIN.maxSentences complete sentences;
   *  - looping: generation stops if a sentence repeats one already said in this reply
   *    or in the previous reply (and sampling penalises recently used tokens).
   * Text after the stop point is never passed to onText, so it is never spoken.
   */
  async reply(userText, { onText, signal } = {}) {
    const t0 = performance.now();
    const stopper = new AbortController();
    const onOuterAbort = () => stopper.abort();
    signal?.addEventListener('abort', onOuterAbort, { once: true });
    const lastReply = [...this.history].reverse().find((m) => m.role === 'assistant')?.content || '';
    const seen = new Set(sentences(lastReply).map(norm));
    let firstTokenMs = null;
    let text = '';
    let timings = null;
    let stopReason = 'eos';
    let done = false;

    const accept = (delta) => {
      const next = text + delta;
      const complete = sentences(next, true);
      // Repeated sentence: cut the reply just before it.
      for (let i = 0; i < complete.length; i++) {
        const key = norm(complete[i]);
        if (key.length > 8 && (seen.has(key) || complete.slice(0, i).map(norm).includes(key))) {
          const keep = complete.slice(0, i).join(' ');
          if (keep.length > text.length) onText?.(keep.slice(text.length));
          text = keep;
          stopReason = 'repeat';
          return false;
        }
      }
      text = next;
      onText?.(delta);
      if (complete.length >= BRAIN.maxSentences) { stopReason = 'sentences'; return false; }
      return true;
    };

    try {
      await this.llm.createChatCompletion({
        messages: this._messages(userText),
        temperature: BRAIN.temperature,
        temp: BRAIN.temperature,
        ...BRAIN.sampling,
        max_tokens: BRAIN.maxReplyTokens,
        cache_prompt: true,
        abortSignal: stopper.signal,
        stream: true,
        onData: (chunk) => {
          if (chunk.timings) timings = chunk.timings;
          const delta = chunk.choices?.[0]?.delta?.content;
          if (done || !delta) return;
          if (firstTokenMs === null) firstTokenMs = performance.now() - t0;
          if (!accept(delta)) { done = true; stopper.abort(); }
        },
      });
      if (!done && timings?.predicted_n >= BRAIN.maxReplyTokens) stopReason = 'max_tokens';
    } catch (err) {
      if (!stopper.signal.aborted) throw err;
    } finally {
      signal?.removeEventListener('abort', onOuterAbort);
    }
    const aborted = !!signal?.aborted;
    if (aborted) stopReason = 'interrupted';
    const clean = text.trim();
    // Barge-in keeps only what was actually generated, so history matches what the user heard.
    if (clean) this.history.push({ role: 'user', content: userText }, { role: 'assistant', content: clean });
    this.lastStats = {
      firstTokenMs,
      totalMs: performance.now() - t0,
      tokPerSec: timings?.predicted_per_second ?? null,
      promptTokPerSec: timings?.prompt_per_second ?? null,
      cachedTokens: timings?.cache_n ?? null,
      promptTokens: timings?.prompt_n ?? null,
      predictedTokens: timings?.predicted_n ?? null,
      stopReason,
    };
    return { text: clean, stats: this.lastStats, aborted };
  }

  reset() { this.history = []; }
}

// Split into sentences. With completeOnly, an unfinished trailing sentence is dropped.
function sentences(text, completeOnly = false) {
  const parts = text.match(/[^.!?]+[.!?]+["')\]]*(\s+|$)|[^.!?]+$/g) || [];
  const out = parts.map((p) => p.trim()).filter(Boolean);
  if (completeOnly && out.length && !/[.!?]["')\]]*$/.test(out[out.length - 1])) out.pop();
  return out;
}
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9 ]+/g, '').replace(/\s+/g, ' ').trim();
