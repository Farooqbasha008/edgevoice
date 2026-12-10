// Brain: a tiny GGUF language model on llama.cpp (WebAssembly, CPU) via wllama.
// wllama runs inference in its own worker, so this module only orchestrates.
import { Wllama } from '@wllama/wllama';
import { BRAIN, MODELS, RUNTIME, THREADS } from './config.js';
import { exampleMessages, systemPrompt } from './agent/persona.js';
import { looksLikeToolCall, parseToolCall } from './agent/toolcall.js';

// One loaded model: a wllama instance plus its metadata.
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
  }

  /** Load the model, prime the persona, and measure decode speed on this device. */
  async load(onProgress) {
    const model = MODELS.brain;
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
   * Prime the persona card and examples into the KV cache (so turn one only reads the user's
   * words) and run a short timed generation to measure decode speed on this device.
   */
  async _prime() {
    const t0 = performance.now();
    let timings = null;
    await this.llm.createChatCompletion({
      messages: this._messages('Say hello in one short sentence.', []),
      temperature: 0, max_tokens: 16, cache_prompt: true, stream: true,
      onData: (c) => { if (c.timings) timings = c.timings; },
    });
    return {
      primeMs: performance.now() - t0,
      benchTokPerSec: timings?.predicted_per_second ?? null,
      benchPromptTokPerSec: timings?.prompt_per_second ?? null,
    };
  }

  lastReply() {
    return [...this.history].reverse().find((m) => m.role === 'assistant')?.content || '';
  }

  /** Record a turn the harness answered itself (a tool), so the conversation stays coherent. */
  remember(userText, reply) {
    this.history.push({ role: 'user', content: userText }, { role: 'assistant', content: reply });
  }

  /**
   * Prompt layout, fixed part first so the KV cache reuses it on every turn:
   *   [persona card + tool list] [example exchanges] | [last N turns] [this user turn]
   */
  _messages(userText, history = this.history) {
    const keep = history.slice(-BRAIN.keepTurns * 2);
    return [{ role: 'system', content: systemPrompt() }, ...exampleMessages(), ...keep, { role: 'user', content: userText }];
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
   *
   * Tool calls: the first characters decide the mode. A reply that opens with a call
   * ("[get_time()]") is buffered, never spoken, and generation stops as soon as the call is
   * complete; it is returned as toolCall for the harness to run.
   */
  async reply(userText, { onText, signal, record = true } = {}) {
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
    let raw = '';
    let mode = null; // null = undecided, 'text', 'tool'
    let toolCall = null;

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
          const choice = chunk.choices?.[0];
          // If the engine itself recognised a structured call, take it directly.
          const tc = choice?.delta?.tool_calls?.[0]?.function;
          if (tc?.name && !done) {
            mode = 'tool';
            raw += JSON.stringify({ name: tc.name, arguments: tc.arguments || '{}' });
          }
          const delta = choice?.delta?.content;
          if (done || (!delta && !tc)) return;
          if (firstTokenMs === null) firstTokenMs = performance.now() - t0;
          if (delta) raw += delta;
          if (mode === null) {
            const looks = looksLikeToolCall(raw);
            if (looks === null) return; // wait for a few more characters
            mode = looks ? 'tool' : 'text';
            if (mode === 'text') { if (!accept(raw.replace(/<\|[^|>]*\|>/g, ''))) { done = true; stopper.abort(); } return; }
          }
          if (mode === 'tool') {
            const call = parseToolCall(raw);
            if (call) { toolCall = call; stopReason = 'tool_call'; done = true; stopper.abort(); }
            return;
          }
          if (!accept(delta.replace(/<\|[^|>]*\|>/g, ''))) { done = true; stopper.abort(); }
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
    // A reply that looked like a call but never completed one: say it plainly instead.
    if (mode === 'tool' && !toolCall && !aborted) {
      toolCall = { error: 'incomplete call', raw };
      stopReason = 'bad_tool_call';
    }
    if (mode === null && raw.trim() && !aborted) { text = raw.replace(/<\|[^|>]*\|>/g, ''); onText?.(text); }
    const clean = text.trim();
    // Barge-in keeps only what was actually generated, so history matches what the user heard.
    if (clean && record) this.history.push({ role: 'user', content: userText }, { role: 'assistant', content: clean });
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
    return { text: clean, stats: this.lastStats, aborted, toolCall };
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
