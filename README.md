# EdgeVoice

A voice assistant that runs entirely in the browser, on the CPU. No server, no GPU. Built for a 6th-gen Core i5 laptop with 4 GB RAM as the floor.

| Stage | Model | Download |
| --- | --- | --- |
| Speech detection | Silero VAD v5 | 2 MB |
| Speech-to-text | Moonshine tiny, int8 (transformers.js) | ~28 MB |
| Brain | SmolLM2-135M-Instruct Q4_0 (llama.cpp via wllama) | 92 MB |
| Voice | tiny-voca-english, 4.5M params (oddadmix, based on n4ze3m/tiny-voca) | 27 MB |

First visit is about 150 MB. Everything is cached after that, and the brain loads offline.

## Run locally

```bash
npm install          # .npmrc skips install scripts (kitten pulls a Node runtime we never use)
npm run dev          # http://localhost:5173
```

Open it in Chrome or Edge, click **Start**, allow the microphone, and talk.

## Deploy

The page must be **cross-origin isolated** (two headers), or WebAssembly runs single-threaded. The config files already set them.

- **Vercel:** import the folder or repo. `vercel.json` sets the build and headers.
- **Netlify:** import it. `netlify.toml` does the same.
- **Any static host:** run `npm run build`, upload `dist/`, and send these on every response:
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

Models stream from the Hugging Face Hub (CORS-enabled), not from your host, so host bandwidth stays at about 25 MB per new visitor.

## How it works (the embedded-systems parts)

- **Fixed core budget.** Ears 1 thread, voice 1 thread, the brain gets the rest (2 on a 4-thread i5). No thread fights another.
- **Wake on speech.** The VAD runs on 32 ms frames, and speech-to-text runs only after a turn ends.
- **Clause streaming.** The reply is cut at the first comma or full stop, so the voice starts before the brain finishes.
- **Prompt cache.** The persona is processed once at load. Each turn only reads the new words.
- **Fast paths.** Time and date are answered without the model.
- **Half-duplex by default.** The mic closes while the agent speaks, so it cannot hear itself. With headphones, turn on "Interrupt by voice" for barge-in.
- **Graceful fallback.** If the voice model fails, the browser's own voice is used. If the mic is blocked, you can type.

The **Performance** panel shows real numbers per turn: voice-to-voice latency, speech-to-text time, time to first word, tokens per second, prompt cache hits and voice real-time factor.

## Files

```
index.html               page
public/mic-processor.js  AudioWorklet: native rate → 16 kHz, 512-sample frames
src/config.js            every tunable number (threads, models, VAD, persona)
src/workers/ears.worker.js   VAD + speech-to-text
src/workers/voice.worker.js  Kitten TTS, one-thread ONNX session
src/brain.js             wllama chat, prompt cache, history
src/text.js              clause splitter, speech cleanup, fast paths
src/audio/player.js      gapless playback queue, instant stop
src/main.js              turn state machine and latency timing
src/ui.js, style.css     interface
```

## Agent harness (src/agent/)

The brain is LFM2.5-230M (149 MB), chosen because it follows instructions best per megabyte
and writes tool calls natively without a slow "thinking" phase. A 230M model knows little, so the
harness supplies what it can't: identity, exact answers and actions. The model only picks and phrases.

- `persona.js` - the persona card and a few example exchanges. Fixed text, processed once at load and
  reused from the KV cache, so it costs nothing per turn.
- `tools.js` - deterministic tools (time, date, timers, calculator). The model calls one, the harness
  runs it and speaks its sentence directly: no second model pass.
- `router.js` + `harness.js` - intent gate: tools are only possible when the words ask for one
  (time, date, timer, maths, remember/recall/forget); otherwise the tool-call token is blocked at the
  sampler. A call to a tool the gate didn't allow is swapped (argument-free tools) or rejected and
  answered in plain speech. Live turns and the bench both go through `think()`.
- `toolcall.js` - detects a call from the first characters of a reply (it is never spoken) and parses
  LFM2.5's Pythonic format, a JSON form, or the engine's own structured call.
- `bench.js` - 16 scripted questions with expected behaviour (identity, tool choice, chat), scored on
  your device during `?selftest` and logged as `bench_case` / `bench_summary`.

## Memory and storage (embedded concepts, in the browser)

| Embedded idea | Here |
|---|---|
| Protected flash partition | `navigator.storage.persist()` asks the browser not to evict the ~260 MB of models (`src/storage.js`) |
| Partition table | `navigator.storage.estimate()` shown in Diagnostics and logged as `storage` |
| Suspend to flash, instant resume | The processed persona prompt (KV cache) is saved to OPFS with wllama's `saveSlotState` and restored on later starts (`hibernate` event). Keyed by a hash of engine, model, context and prompt text, so a stale cache is never restored |
| Fixed-size log partition | Conversation log in IndexedDB is a ring buffer of the last 300 turns |
| RAM vs disk paging (MemGPT) | Context window = working memory; facts in IndexedDB = long-term memory, paged in by keyword before each turn (`src/agent/memory.js`). The harness pages, not the model |

Memory tools: `remember`, `recall`, `forget`. Everything stays on the device; "Forget everything" in
Diagnostics wipes it. Personal facts are never sent in telemetry (only with `?debug`).

## Telemetry and self-test

The self-test runs by itself in the background after 45 s with nobody talking (once per build per
device, then daily; `?selftest` makes it due every visit). It is silent, keeps the mic listening, and
is cancelled the instant someone speaks or types, so the person is always answered first.


Every stage logs structured events (load times, per-turn timeline, per-clause voice timing, VAD cost,
audio gaps, main-thread stalls, errors). They show in the **Diagnostics** panel and are posted to
`/api/log`, a tiny Vercel function that writes each event as one `EV {...}` line in the runtime logs.
Only numbers are sent by default; spoken text is included only with `?debug` in the URL.
Add `?notelemetry` to turn sending off.

**Self-test:** open the site with `?selftest`, tap Start. It measures, with no human in the loop:
voice speed (fixed sentences), ears accuracy (the voice's audio transcribed back, word error rate),
brain speed (fixed prompts), and one full spoken turn. Or press **Run self-test** in Diagnostics.

The voice's phonemizer is the JavaScript port of [dizione](https://github.com/n4ze3m/dizione)
from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0), vendored in `src/vendor/dizione`.
