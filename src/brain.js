// Brain: a tiny GGUF language model on llama.cpp (WebAssembly, CPU) via wllama.
// wllama runs inference in its own worker, so this module only orchestrates.
import { Wllama } from '@wllama/wllama';
import { BRAIN, MODELS, RUNTIME, THREADS } from './config.js';
import { exampleMessages, systemPrompt } from './agent/persona.js';
import { looksLikeToolCall, parseToolCall } from './agent/toolcall.js';
import { blobGet, blobPrune, blobPut, hashKey } from './storage.js';

const ENGINE_VERSION = '4.0.0'; // a saved prompt cache only restores into the same engine and model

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

  /** Load the model, restore or build the persona's prompt cache, and measure decode speed. */
  async load(onProgress) {
    const model = MODELS.brain;
    const e = await loadEngine(model, onProgress);
    this._use(e);
    this.toolBan = await this._toolBanBias();
    const hibernate = await this._restorePersona();
    const bench = await this._prime();
    if (!hibernate.restored) Object.assign(hibernate, await this._savePersona());
    return { ms: e.loadMs, threads: this.threads, model: model.label, key: model.key, sizeMB: model.approxMB, ...bench, hibernate };
  }

  // ---------- hibernate: the persona's processed prompt, saved to storage ----------
  // Like a device that suspends RAM to flash and resumes instantly: after the first start,
  // the KV cache holding the processed persona card and examples is written to OPFS, and later
  // starts load it back instead of re-reading ~600 tokens. The file name is a hash of
  // everything that shapes that cache (engine, model, context size, prompt text including
  // today's date), so a changed prompt or model never restores a stale cache.

  _snapshotName() {
    const fixed = JSON.stringify(this._messages('', []).slice(0, -1));
    return `kv-${hashKey([ENGINE_VERSION, this.model.file, BRAIN.ctx, fixed].join('|'))}.bin`;
  }

  async _restorePersona() {
    const name = this._snapshotName();
    const out = { name, restored: false };
    const t0 = performance.now();
    try {
      const data = await blobGet(name);
      if (!data) return { ...out, reason: 'none saved' };
      out.bytes = data.byteLength;
      out.tokens = await this.llm.restoreSlotState(data, 0);
      out.restored = out.tokens > 0;
      out.restoreMs = performance.now() - t0;
    } catch (err) {
      out.error = String(err?.message || err).slice(0, 200);
      blobPrune('kv-', '').catch(() => {}); // unusable snapshot: drop it, rebuild below
    }
    return out;
  }

  async _savePersona() {
    const name = this._snapshotName();
    const t0 = performance.now();
    try {
      const state = await this.llm.saveSlotState(0);
      const where = await blobPut(name, state);
      await blobPrune('kv-', name); // keep only the current snapshot
      return { savedBytes: state.byteLength, saveMs: performance.now() - t0, savedTo: where };
    } catch (err) {
      return { saveError: String(err?.message || err).slice(0, 200) };
    }
  }

  /** Logit bias that makes the tool-call start token impossible (sampler-level gate). */
  async _toolBanBias() {
    const bias = {};
    try {
      for (const s of ['<|tool_call_start|>']) {
        const ids = await this.llm.tokenize(s, { parseSpecial: true });
        if (ids.length === 1) bias[String(ids[0])] = -100;
      }
    } catch { /* engine without tokenize: the text-mode guard below still applies */ }
    return bias;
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
      primeCachedTokens: timings?.cache_n ?? null,
      primePromptTokens: timings?.prompt_n ?? null,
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
  _messages(userText, history = this.history, notes = []) {
    // Block eviction: when the window is full, drop the oldest HALF at once instead of one turn
    // per turn. Dropping one turn every turn changes the start of the history each time, so the
    // engine must re-read all of it (~4 s at ~100 tokens/s); dropping in blocks keeps the cached
    // prompt valid for several turns in a row, re-reading only occasionally.
    const max = BRAIN.keepTurns * 2;
    if (history === this.history) {
      this.base = Math.min(this.base || 0, history.length);
      if (history.length - this.base > max) this.base = history.length - max / 2;
      if (this.base % 2) this.base++; // keep user/assistant pairs together
    }
    const keep = history === this.history ? history.slice(this.base) : history.slice(-max);
    // Recalled facts ride along with this turn only (never in the fixed prefix, so the cached
    // persona stays valid, and never in history, so they don't pile up).
    const content = notes.length ? `(You remember: ${notes.join('. ')}.)\n${userText}` : userText;
    return [{ role: 'system', content: systemPrompt() }, ...exampleMessages(), ...keep, { role: 'user', content }];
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
  async reply(userText, { onText, signal, record = true, notes = [], allowTools = true, temperature = BRAIN.temperature } = {}) {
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

    // Text reaches the voice only once it can't be a repeat. While the sentence being written
    // still matches the start of one Nova already said (last reply, or earlier in this one), it
    // is held back; if it completes as a repeat it is dropped unspoken. Before this, the check ran
    // only on finished sentences, after their first clause had already been spoken.
    let spoken = 0; // characters of `text` already passed to onText
    const prior = [...seen];
    const release = (upTo) => { if (upTo > spoken) { onText?.(text.slice(spoken, upTo)); spoken = upTo; } };
    const accept = (delta) => {
      const next = text + delta;
      const complete = sentences(next, true);
      for (let i = 0; i < complete.length; i++) {
        const key = norm(complete[i]);
        if (key.length > 8 && (seen.has(key) || complete.slice(0, i).map(norm).includes(key))) {
          text = complete.slice(0, i).join(' ');
          release(text.length);
          stopReason = 'repeat';
          return false;
        }
      }
      text = next;
      const doneLen = completeLength(text);
      const tail = norm(text.slice(doneLen));
      const earlier = complete.map(norm);
      const mightRepeat = tail.length > 0 && (prior.some((k) => k.startsWith(tail)) || earlier.some((k) => k.startsWith(tail)));
      release(mightRepeat ? doneLen : text.length);
      if (complete.length >= BRAIN.maxSentences) { release(text.length); stopReason = 'sentences'; return false; }
      return true;
    };

    try {
      await this.llm.createChatCompletion({
        messages: this._messages(userText, this.history, notes),
        temperature,
        temp: temperature,
        ...BRAIN.sampling,
        max_tokens: BRAIN.maxReplyTokens,
        cache_prompt: true,
        abortSignal: stopper.signal,
        stream: true,
        ...(allowTools ? {} : { logit_bias: this.toolBan || {} }),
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
          if (mode === null && !allowTools) mode = 'text';
          if (mode === null) {
            const looks = looksLikeToolCall(raw);
            if (looks === null) return; // wait for a few more characters
            mode = looks ? 'tool' : 'text';
            if (mode === 'text') { if (!accept(cleanDelta(raw))) { done = true; stopper.abort(); } return; }
          }
          if (mode === 'tool') {
            const call = parseToolCall(raw);
            if (call) { toolCall = call; stopReason = 'tool_call'; done = true; stopper.abort(); }
            return;
          }
          if (!accept(cleanDelta(delta))) { done = true; stopper.abort(); }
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
    if (mode === 'text' && !aborted && stopReason !== 'repeat') release(text.length);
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

  reset() { this.history = []; this.base = 0; }
}

// Split into sentences. With completeOnly, an unfinished trailing sentence is dropped.
function sentences(text, completeOnly = false) {
  const parts = text.match(/[^.!?]+[.!?]+["')\]]*(\s+|$)|[^.!?]+$/g) || [];
  const out = parts.map((p) => p.trim()).filter(Boolean);
  if (completeOnly && out.length && !/[.!?]["')\]]*$/.test(out[out.length - 1])) out.pop();
  return out;
}
/** Length of the leading run of finished sentences in text. */
function completeLength(text) {
  let end = 0;
  const re = /[.!?]+["')\]]*(?=\s|$)/g;
  let m;
  while ((m = re.exec(text))) end = m.index + m[0].length;
  return end;
}
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9 ]+/g, '').replace(/\s+/g, ' ').trim();

/** Special tokens and stray call syntax must never reach the voice. */
function cleanDelta(s) {
  return s.replace(/<\|[^|>]*\|>/g, '').replace(/\[[a-z_]+\([^)\]]*\)\]/gi, '');
}
