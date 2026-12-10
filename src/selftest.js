// Self-test: measures every stage on this device with no human in the loop.
// 1) voice: synthesize fixed sentences   2) ears: transcribe that audio back (loopback, gives WER)
// 3) brain: scored test bench            4) one full spoken turn end to end
// Everything is logged as telemetry events named selftest_*.
import { telemetry } from './telemetry.js';
import { runBench } from './agent/bench.js';

const SENTENCES = [
  'Hello! How can I help you today?',
  'The meeting moved to three thirty, so we still have time for lunch.',
  'Small models can run on an ordinary laptop, without a graphics card, and still sound natural.',
];

const words = (s) => s.toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
export function wer(ref, hyp) {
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

  // 3: brain test bench: identity, tool choice and chat, scored against expectations.
  const brain = hooks.brain;
  brain.reset();
  const bench = await runBench(brain, (rec) => telemetry.log('bench_case', rec));
  telemetry.log('bench_summary', bench);
  summary.llm.push({ firstTokenMs: bench.avgFirstTokenMs });
  say(`Brain test: ${bench.passed}/${bench.total} passed (who-am-I ${bench.identity}, tools ${bench.tools}, memory ${bench.memory}, chat ${bench.chat}).`);
  for (const f of bench.failed.slice(0, 6)) say(`  ✗ ${f}`);
  const avg = (k) => summary.llm.reduce((a, s) => a + (s[k] || 0), 0) / summary.llm.length;

  // 4: one full turn, spoken out loud (typed input, so no mic needed).
  const t = await hooks.turn('Who are you?');
  brain.reset();
  const firstAudio = t.firstAudioAt ? t.firstAudioAt - t.tEnd : null;
  say(`Full turn: first sound after ${firstAudio ? Math.round(firstAudio) : '–'} ms, ${t.gaps} gaps`);

  const result = {
    ms: performance.now() - t0,
    brain: brain.model?.key,
    ttsXRealtime: summary.tts.length ? summary.tts.length / summary.tts.reduce((a, b) => a + b, 0) : null,
    sttWer: summary.stt.length ? summary.stt.reduce((a, b) => a + (b ?? 1), 0) / summary.stt.length : null,
    llmFirstTokenMs: avg('firstTokenMs'),
    llmTokPerSec: hooks.brain.lastStats?.tokPerSec ?? null,
    benchPassed: bench.passed,
    benchTotal: bench.total,
    turnFirstAudioMs: firstAudio,
    turnGaps: t.gaps,
  };
  telemetry.log('selftest_summary', result);
  return result;
}
