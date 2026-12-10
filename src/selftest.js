// Self-test: measures every stage on this device with no human in the loop.
// 1) voice: synthesize fixed sentences   2) ears: transcribe that audio back (loopback, gives WER)
// 3) brain: fixed prompts                4) one full spoken turn end to end
// Everything is logged as telemetry events named selftest_*.
import { telemetry } from './telemetry.js';

const SENTENCES = [
  'Hello! How can I help you today?',
  'The meeting moved to three thirty, so we still have time for lunch.',
  'Small models can run on an ordinary laptop, without a graphics card, and still sound natural.',
];
const PROMPTS = [
  'Hi there!',
  'What is a good name for a black cat?',
  'Give me one tip to sleep better.',
];

const words = (s) => s.toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function wer(ref, hyp) {
  const r = words(ref), h = words(hyp);
  const d = Array.from({ length: r.length + 1 }, (_, i) => [i, ...Array(h.length).fill(0)]);
  for (let j = 1; j <= h.length; j++) d[0][j] = j;
  for (let i = 1; i <= r.length; i++) {
    for (let j = 1; j <= h.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
    }
  }
  return r.length ? d[r.length][h.length] / r.length : 0;
}

function resample(pcm, from, to) {
  const ratio = from / to;
  const out = new Float32Array(Math.floor(pcm.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const x = i * ratio, i0 = Math.floor(x), f = x - i0;
    out[i] = pcm[i0] * (1 - f) + (pcm[i0 + 1] ?? pcm[i0]) * f;
  }
  return out;
}

export async function runSelfTest(hooks, say) {
  const t0 = performance.now();
  const summary = { tts: [], stt: [], llm: [] };
  telemetry.log('selftest', { phase: 'start' });

  // 1 + 2: voice, then hear it back.
  if (!hooks.nativeVoice) {
    for (const text of SENTENCES) {
      const m = await hooks.synth(text);
      if (m.type === 'error') { telemetry.log('selftest_tts', { ok: false, error: m.message }); continue; }
      const s = m.stats;
      summary.tts.push(s.rtf);
      telemetry.log('selftest_tts', { ok: true, chars: s.chars, phonemes: s.phonemes, g2pMs: s.phonemizeMs, inferMs: s.inferMs, audioMs: s.audioMs, rtf: s.rtf, unknown: s.unknown, text });
      if (hooks.hasEars) {
        const r = await hooks.transcribe(resample(m.pcm, m.sampleRate, 16000));
        const e = r.error ? null : wer(text, r.text);
        summary.stt.push(e);
        telemetry.log('selftest_stt', { ok: !r.error, error: r.error, ms: r.ms, audioMs: r.audioMs, rtf: r.ms / Math.max(r.audioMs, 1), wer: e, heard: r.text, said: text });
      }
    }
    say(`Voice: ${summary.tts.map((x) => `${(1 / x).toFixed(0)}× real time`).join(', ')}`);
    if (summary.stt.length) say(`Ears (loopback): word error ${summary.stt.map((x) => (x === null ? 'err' : `${Math.round(x * 100)}%`)).join(', ')}`);
  }

  // 3: brain alone.
  const brain = hooks.brain;
  brain.reset();
  for (const p of PROMPTS) {
    const { text, stats } = await brain.reply(p);
    summary.llm.push(stats);
    telemetry.log('selftest_llm', { prompt: p, reply: text.slice(0, 300), ...stats, tokens: Math.round((stats.tokPerSec || 0) * ((stats.totalMs - (stats.firstTokenMs || 0)) / 1000)) });
  }
  brain.reset();
  const avg = (k) => summary.llm.reduce((a, s) => a + (s[k] || 0), 0) / summary.llm.length;
  say(`Brain: first word ${Math.round(avg('firstTokenMs'))} ms, ${avg('tokPerSec').toFixed(1)} tokens/s`);

  // 4: one full turn, spoken out loud (typed input, so no mic needed).
  const t = await hooks.turn('Hi! Tell me something fun in one sentence.');
  brain.reset();
  const firstAudio = t.firstAudioAt ? t.firstAudioAt - t.tEnd : null;
  say(`Full turn: first sound after ${firstAudio ? Math.round(firstAudio) : '–'} ms, ${t.gaps} gaps`);

  // 5: instant layer (no model) on a typed greeting.
  const ti = await hooks.turn('Hello!');
  brain.reset();
  const instantAudio = ti.firstAudioAt ? ti.firstAudioAt - ti.tEnd : null;
  say(`Instant reply: first sound after ${instantAudio ? Math.round(instantAudio) : '–'} ms`);

  const result = {
    ms: performance.now() - t0,
    brain: brain.model?.key,
    instantFirstAudioMs: instantAudio,
    ttsXRealtime: summary.tts.length ? summary.tts.length / summary.tts.reduce((a, b) => a + b, 0) : null,
    sttWer: summary.stt.length ? summary.stt.reduce((a, b) => a + (b ?? 1), 0) / summary.stt.length : null,
    llmFirstTokenMs: avg('firstTokenMs'),
    llmTokPerSec: avg('tokPerSec'),
    turnFirstAudioMs: firstAudio,
    turnGaps: t.gaps,
  };
  telemetry.log('selftest_summary', result);
  return result;
}
