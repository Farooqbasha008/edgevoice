// Orchestrator: wires ears → brain → voice and keeps the turn state machine.
// States: off → loading → listening → hearing → thinking → speaking → listening …
// Every stage reports to telemetry, so a slow or broken turn can be traced to its cause.
import { Brain } from './brain.js';
import { Player } from './audio/player.js';
import { ClauseSplitter } from './text.js';
import { BRAIN, MODELS, THREADS, VAD, VOICE } from './config.js';
import { ui } from './ui.js';
import { DEBUG, probeDevice, startWatchers, telemetry } from './telemetry.js';
import { runSelfTest, wer } from './selftest.js';
import { toolByName } from './agent/tools.js';
import { memory } from './agent/memory.js';
import { think } from './agent/harness.js';
import { collapseRepeats, looksUnfinished, needsClarify } from './agent/utterance.js';
import { requestPersistence, storageReport } from './storage.js';

const S = { state: 'off', bargeIn: false, nativeVoice: false, turn: 0, stateSince: performance.now() };
let ctx, player, ears, voice, brain, micStream;
let turn = null; // per-turn bookkeeping
const pending = new Map(); // self-test request id → resolver
const fromWall = (wall) => wall - performance.timeOrigin; // worker wall-clock ms → page performance.now()

function setState(s) {
  const now = performance.now();
  if (s !== S.state) telemetry.log('state', { from: S.state, to: s, afterMs: now - S.stateSince });
  S.state = s;
  S.stateSince = now;
  ui.state(s);
}

// ---------- loading ----------

async function start() {
  ui.lockStart(true);
  setState('loading');
  const device = probeDevice();
  telemetry.log('session', {
    device, threads: THREADS, url: location.pathname + location.search,
    models: { stt: earsChoice().id, tts: MODELS.tts.repo, brain: MODELS.brain.file },
    vad: VAD, brainCfg: { ctx: BRAIN.ctx, maxReplyTokens: BRAIN.maxReplyTokens, keepTurns: BRAIN.keepTurns },
  });
  ui.log('sys', `Cores: ${device.cores || '?'} · threads → brain ${THREADS.brain}, speech-to-text ${THREADS.stt}, voice ${THREADS.voice} · isolated: ${device.isolated}`);

  // Protect downloaded models from eviction (the browser's "flash partition"), then report usage.
  requestPersistence().then(async (p) => {
    const [r, m] = await Promise.all([storageReport(), memory.stats().catch(() => null)]);
    telemetry.log('storage', { ...p, ...(r || {}), memory: m });
    ui.storage(r, m);
  });

  // The AudioContext must be created inside the click handler (autoplay rules, iOS).
  ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.resume();
  telemetry.log('audio', { sampleRate: ctx.sampleRate, baseLatencyMs: (ctx.baseLatency || 0) * 1000, outputLatencyMs: (ctx.outputLatency || 0) * 1000 });
  player = new Player(ctx);
  player.onFirstAudio = (at) => { if (turn && !turn.firstAudioAt) { turn.firstAudioAt = at; reportTurn(); } };
  player.onIdle = () => maybeFinishTurn();
  player.onGap = (ms) => { if (turn) { turn.gaps++; turn.gapMs += ms; } telemetry.log('audio_gap', { turn: turn?.id, ms }); };

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    const st = micStream.getAudioTracks()[0]?.getSettings?.() || {};
    telemetry.log('mic', { ok: true, sampleRate: st.sampleRate, echoCancellation: st.echoCancellation, noiseSuppression: st.noiseSuppression });
  } catch (err) {
    telemetry.log('mic', { ok: false, error: err.name });
    ui.log('err', `Microphone blocked (${err.name}). You can still type below.`);
  }

  ui.progressPlan({ ears: MODELS.vad.approxMB + earsChoice().approxMB, brain: MODELS.brain.approxMB, voice: MODELS.tts.approxMB });

  const t0 = performance.now();
  const timed = (name, p) => {
    const ts = performance.now();
    return p.then(
      (v) => { telemetry.log('load', { part: name, ok: true, ms: performance.now() - ts, ...(v || {}) }); return v; },
      (e) => { telemetry.log('load', { part: name, ok: false, ms: performance.now() - ts, error: String(e?.message || e).slice(0, 300) }); throw e; },
    );
  };
  const results = await Promise.allSettled([timed('ears', loadEars()), timed('voice', loadVoice()), timed('brain', loadBrain())]);
  results.forEach((r, i) => { if (r.status === 'rejected') ui.log('err', `${['Ears', 'Voice', 'Brain'][i]} failed: ${r.reason?.message || r.reason}`); });
  if (results[2].status === 'rejected') { setState('off'); ui.lockStart(false); return; }
  S.earsReady = results[0].status === 'fulfilled';
  if (results[1].status === 'rejected') { S.nativeVoice = true; ui.log('sys', 'Using the browser’s built-in voice instead.'); }
  const readyMs = performance.now() - t0;
  telemetry.log('ready', { ms: readyMs, ears: results[0].status === 'fulfilled', voice: !S.nativeVoice, mic: !!micStream });
  ui.log('sys', `Ready in ${(readyMs / 1000).toFixed(1)} s. ${micStream && results[0].status === 'fulfilled' ? 'Just start talking.' : 'Type a message below.'}`);
  ui.enableTyping(true);
  ui.enableSelfTest(true);
  setState('listening');
  if (micStream && results[0].status === 'fulfilled') await startMic();
  ui.enableEarsTest(!!(micStream && S.earsReady));
  startIdleSelfTest();
}

function earsChoice() {
  return MODELS.ears.find((m) => m.key === ui.selectedEars()) || MODELS.ears[0];
}

function loadEars() {
  return new Promise((resolve, reject) => {
    ears = new Worker(new URL('./workers/ears.worker.js', import.meta.url), { type: 'module' });
    ears.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress') ui.progress(`ears:${m.stage}:${m.file}`, 'ears', m.loaded, m.total);
      else if (m.type === 'ready') { ui.progressDone('ears'); resolve(m.detail); }
      else if (m.type === 'error' && m.stage === 'load') reject(new Error(m.message));
      else onEars(m);
    };
    ears.onerror = (e) => reject(new Error(e.message || 'ears worker crashed'));
    const ch = new MessageChannel();
    ears._micPort = ch.port1; // handed to the worklet later
    ears.postMessage({ type: 'init', port: ch.port2, model: earsChoice().key }, [ch.port2]);
  });
}

function loadVoice() {
  return new Promise((resolve, reject) => {
    voice = new Worker(new URL('./workers/voice.worker.js', import.meta.url), { type: 'module' });
    voice.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress') ui.progress('voice', 'voice', m.loaded, m.total);
      else if (m.type === 'ready') { ui.progressDone('voice'); resolve(m.detail); }
      else if (m.type === 'error' && m.stage === 'load') reject(new Error(m.message));
      else onVoice(m);
    };
    voice.onerror = (e) => reject(new Error(e.message || 'voice worker crashed'));
    voice.postMessage({ type: 'init' });
  });
}

async function loadBrain() {
  brain = new Brain();
  const info = await brain.load((loaded, total) => ui.progress('brain', 'brain', loaded, total));
  ui.progressDone('brain');
  ui.hud({ brainLoadMs: info.ms, brainThreads: info.threads, model: info.model });
  telemetry.log('brain_bench', { key: info.key, tokPerSec: info.benchTokPerSec, promptTokPerSec: info.benchPromptTokPerSec, primeMs: info.primeMs, primeCachedTokens: info.primeCachedTokens, primePromptTokens: info.primePromptTokens });
  telemetry.log('hibernate', info.hibernate);
  const h = info.hibernate;
  if (h?.restored) ui.log('sys', `Persona restored from storage (${h.tokens} tokens in ${Math.round(h.restoreMs)} ms).`);
  return info;
}

async function startMic() {
  await ctx.audioWorklet.addModule('/mic-processor.js');
  const src = ctx.createMediaStreamSource(micStream);
  const node = new AudioWorkletNode(ctx, 'mic-processor', { numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1 });
  node.port.postMessage({ type: 'connect', port: ears._micPort }, [ears._micPort]);
  src.connect(node);
}

// ---------- ears ----------

function onEars(m) {
  if (m.type === 'speech_start') {
    S.lastActivity = performance.now();
    if (S.selftest?.background) stopSelfTest('user started talking');
    if (S.pendingSpeech) clearTimeout(S.pendingSpeech.timer); // they're finishing the sentence
    telemetry.log('vad', { event: 'start', inState: S.state });
    if (S.state === 'speaking' || S.state === 'thinking') {
      if (S.bargeIn) interrupt('you started talking');
      else return;
    }
    setState('hearing');
  } else if (m.type === 'speech_discarded') {
    telemetry.log('vad', { event: 'discarded', voicedMs: m.voicedMs, speechMs: m.speechMs, rmsDb: m.rmsDb, reason: m.reason });
    if (S.pendingSpeech) S.pendingSpeech.timer = setTimeout(commitPending, 600);
    if (S.state === 'hearing') setState('listening');
  } else if (m.type === 'speech_end') {
    telemetry.log('vad', { event: 'end', audioMs: m.audioMs, silenceWaitMs: m.silenceWaitMs, backlog: m.backlog });
    if (!S.bargeIn) ears.postMessage({ type: 'pause' }); // half-duplex: deaf while answering
    setState('thinking');
  } else if (m.type === 'transcript') {
    telemetry.log('stt', { model: earsChoice().key, ms: m.sttMs, runMs: m.sttRunMs, audioMs: m.audioMs, rtf: m.sttRunMs / Math.max(m.audioMs, 1), chars: m.text.length, ...m.level, text: telemetry.text(m.text) });
    if (S.earsTest) { earsTestStep(m); return; }
    if (!m.text || !/[a-z0-9]/i.test(m.text)) { resumeListening(); return; }
    const echo = echoScore(m.text);
    if (echo) {
      // Nova's own voice came back through the mic (speakers, room echo): ignore it.
      telemetry.log('echo_dropped', { ...echo, text: telemetry.text(m.text) });
      setState('listening');
      resumeListening();
      return;
    }
    onHeard(m);
  } else if (m.type === 'compared') {
    pending.get(`cmp:${m.id}`)?.(m);
  } else if (m.type === 'transcribed') {
    pending.get(`stt:${m.id}`)?.(m);
  } else if (m.type === 'stats') {
    telemetry.log('vad_stats', m);
  } else if (m.type === 'vad_ok') {
    telemetry.log('vad', { event: 'warm', silenceProb: m.silenceProb });
  } else if (m.type === 'error') {
    telemetry.log('error', { where: 'ears', message: m.message });
    ui.log('err', `Ears: ${m.message}`);
  }
}

// ---------- a turn ----------

async function runTurn(userText, { tEnd = performance.now(), sttMs = null, audioMs = null, source = 'voice', scripted = null } = {}) {
  if (source !== 'selftest') {
    S.lastActivity = performance.now();
    if (S.selftest) await stopSelfTest(`${source} turn`); // the person comes first
  }
  if (turn) interrupt('new turn');
  const id = ++S.turn;
  turn = {
    id, tEnd, sttMs, speechMs: audioMs, source, sent: 0, got: 0, llmDone: false, firstAudioAt: null, firstClauseAt: null,
    abort: new AbortController(), firstTokenMs: null, clauses: [], gaps: 0, gapMs: 0, synthMs: 0, audioMs: 0,
  };
  if (!scripted) ui.log('user', userText);
  // Half-duplex: keep the mic deaf while Nova speaks, also for typed turns and announcements,
  // or she would hear herself and answer her own voice.
  if (!S.bargeIn) ears?.postMessage({ type: 'pause' });
  setState('thinking');
  player.beginTurn();
  const bubble = ui.log('agent', '');
  const t = turn;

  const say = (clause) => {
    if (t.firstClauseAt === null) t.firstClauseAt = performance.now() - t.tEnd;
    if (S.nativeVoice) return speakNative(clause, id);
    t.sent++;
    voice.postMessage({ type: 'speak', text: clause, id: t.sent, turn: id });
  };

  // Announcements (a timer going off) are spoken without asking the brain.
  if (scripted) {
    bubble.textContent = scripted;
    say(scripted);
    t.llmDone = true; t.replyChars = scripted.length; t.replyText = scripted;
    reportTurn(); maybeFinishTurn();
    return id;
  }

  const splitter = new ClauseSplitter(say);
  // Page in long-term memory: facts that share words with what the user just said.
  const tm = performance.now();
  const notes = (await memory.recall(userText, 2).catch(() => [])).map((f) => f.text);
  t.memory = { notes: notes.length, ms: performance.now() - tm };
  const { text, stats, aborted, toolCall, gate } = await think(brain, userText, {
    notes,
    signal: t.abort.signal,
    onText: (d) => {
      if (turn?.id !== id) return;
      if (t.firstTokenMs === null) t.firstTokenMs = performance.now() - t.tEnd;
      bubble.textContent += d;
      ui.scroll();
      splitter.push(d);
    },
  });
  t.llm = stats;
  t.gate = gate;
  t.replyChars = text.length;
  t.replyText = text;
  t.userText = userText;
  if (turn?.id !== id) { finishTurnLog(t, 'interrupted'); return id; }
  if (toolCall && !aborted) {
    // The brain chose a tool: run it and speak its answer directly (no second model pass).
    const r = await runTool(toolCall);
    t.tool = { name: toolCall.name || null, args: toolCall.args || null, ok: !r.error, error: r.error || null, ms: r.ms };
    if (t.firstTokenMs === null) t.firstTokenMs = performance.now() - t.tEnd;
    bubble.textContent = r.say;
    say(r.say);
    brain.remember(userText, r.say);
    t.replyChars = r.say.length; t.replyText = r.say;
    t.llmDone = true;
    t.userText = userText;
    reportTurn(); maybeFinishTurn();
    return id;
  }
  if (!aborted) splitter.flush();
  bubble.textContent = text || (aborted ? '…' : '(no reply)');
  t.llmDone = true;
  reportTurn();
  maybeFinishTurn();
  return id;
}

/** Execute a parsed tool call. Unknown tools and bad arguments degrade to a spoken apology. */
async function runTool(call) {
  const t0 = performance.now();
  const tool = call.name && toolByName(call.name);
  let r;
  if (call.error || !tool) r = { say: "Sorry, I didn't manage to do that.", error: call.error || `unknown tool ${call.name}` };
  else {
    try { r = await tool.run(call.args || {}, { onTimer: onTimerDone }); }
    catch (err) { r = { say: "Sorry, I didn't manage to do that.", error: String(err?.message || err) }; }
  }
  r.ms = performance.now() - t0;
  const args = tool?.private ? telemetry.text(JSON.stringify(call.args || {})) : call.args || null;
  telemetry.log('tool', { name: call.name || null, args, ok: !r.error, error: r.error || null, ms: r.ms, raw: tool?.private ? telemetry.text(call.raw || '') : (call.raw || '').slice(0, 200) });
  return r;
}

function onTimerDone({ label }) {
  const text = label ? `Your ${label} timer is done.` : 'Your timer is done.';
  telemetry.log('timer_done', { label: !!label });
  ui.log('sys', `⏰ ${text}`);
  // Speak it as soon as Nova is not busy talking.
  const go = () => { if (turn || S.state === 'loading' || S.state === 'off') { setTimeout(go, 500); return; } runTurn('', { source: 'timer', scripted: text }); };
  go();
}

function onVoice(m) {
  if (m.type === 'audio') {
    if (!turn || m.turn !== turn.id) return;
    turn.got++;
    if (S.state !== 'speaking') setState('speaking');
    const s = m.stats;
    turn.synthMs += s.phonemizeMs + s.inferMs;
    turn.audioMs += s.audioMs;
    turn.clauses.push({ chars: s.chars, phonemes: s.phonemes, waitMs: s.waitedMs, g2pMs: s.phonemizeMs, inferMs: s.inferMs, audioMs: s.audioMs, readyAt: performance.now() - turn.tEnd });
    if (s.unknown?.length) telemetry.log('tts_unknown', { turn: turn.id, symbols: s.unknown.slice(0, 10) });
    player.enqueue(m.pcm, m.sampleRate);
  } else if (m.type === 'warning') {
    telemetry.log('warning', { where: m.where, message: m.message });
  } else if (m.type === 'error') {
    telemetry.log('error', { where: 'voice', stage: m.stage, message: m.message, turn: m.turn });
    ui.log('err', `Voice: ${m.message}`);
    if (turn) { turn.got++; maybeFinishTurn(); }
  }
}

function speakNative(text, id) {
  if (!('speechSynthesis' in self)) return;
  turn.sent++;
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.05;
  u.onstart = () => { if (turn?.id === id) { setState('speaking'); if (!turn.firstAudioAt) { turn.firstAudioAt = performance.now(); reportTurn(); } } };
  u.onend = u.onerror = () => { if (turn?.id === id) { turn.got++; maybeFinishTurn(true); } };
  speechSynthesis.speak(u);
}

function maybeFinishTurn(native = false) {
  if (!turn || !turn.llmDone || turn.got < turn.sent) return;
  if (!native && player.playing) return;
  if (native && speechSynthesis.speaking) return;
  const t = turn;
  turn = null;
  if (t.replyText) S.lastSpoken = { text: t.replyText, endedAt: performance.now() };
  finishTurnLog(t, 'done');
  // Episodic memory: a dated log of real conversations (not tests or announcements).
  if (t.userText && (t.source === 'voice' || t.source === 'typed')) {
    memory.logEpisode(t.userText, t.replyText || '', { tool: t.tool?.name || null }).catch(() => {});
  }
  pending.get(`turn:${t.id}`)?.(t);
  resumeListening();
}

/** One line per turn with the full timeline, all relative to the moment the user stopped. */
function finishTurnLog(t, outcome) {
  telemetry.log('turn', {
    id: t.id, outcome, source: t.source, ears: earsChoice().key,
    speechMs: t.speechMs, sttMs: t.sttMs,
    firstTokenMs: t.firstTokenMs, firstClauseMs: t.firstClauseAt, firstAudioMs: t.firstAudioAt ? t.firstAudioAt - t.tEnd : null,
    endMs: performance.now() - t.tEnd,
    llm: t.llm, gate: t.gate || null, tool: t.tool ? { ...t.tool, args: toolByName(t.tool.name)?.private ? null : t.tool.args } : null, memory: t.memory || null, replyChars: t.replyChars, reply: telemetry.text(t.replyText || ''),
    tts: { clauses: t.clauses.length, synthMs: t.synthMs, audioMs: t.audioMs, rtf: t.audioMs ? t.synthMs / t.audioMs : null },
    clauses: t.clauses, gaps: t.gaps, gapMs: t.gapMs, nativeVoice: S.nativeVoice,
  });
}

// ---------- input stage: what was heard, before the brain sees it ----------

const HOLD_MS = 1600;   // how long to wait for the rest of an unfinished sentence
const MAX_HOLDS = 2;    // never wait more than twice in a row

/** A transcript arrived: clean it, wait for the rest if it was cut off, or ask again if it's noise. */
function onHeard(m) {
  const fixed = collapseRepeats(m.text);
  if (fixed.dropped) telemetry.log('stt_loop', { dropped: fixed.dropped });
  const p = S.pendingSpeech;
  if (p) clearTimeout(p.timer);
  const text = p ? `${p.text} ${fixed.text}`.trim() : fixed.text;
  const holds = p ? p.holds : 0;
  const info = { tEnd: fromWall(m.tEnd), sttMs: m.sttMs, audioMs: (p?.audioMs || 0) + m.audioMs, level: m.level };
  S.pendingSpeech = null;

  // Cut off mid-sentence at a pause ("What are the"): keep listening and join the next part.
  if (looksUnfinished(text) && holds < MAX_HOLDS) {
    telemetry.log('hold', { holds: holds + 1, text: telemetry.text(text) });
    ui.log('sys', `… ${text}`);
    S.pendingSpeech = { text, holds: holds + 1, audioMs: info.audioMs, info, timer: setTimeout(commitPending, HOLD_MS) };
    setState('listening');
    resumeListening();
    return;
  }
  if (needsClarify(text, m.level)) {
    telemetry.log('clarify', { rmsDb: m.level?.rmsDb, text: telemetry.text(text) });
    ui.log('user', text);
    runTurn(text, { ...info, scripted: "Sorry, I didn't catch that. Could you say it again?" });
    return;
  }
  runTurn(text, info);
}

/** The pause after an unfinished sentence lasted: answer what we have. */
function commitPending() {
  const p = S.pendingSpeech;
  if (!p || turn) return;
  S.pendingSpeech = null;
  telemetry.log('hold', { committed: true, holds: p.holds });
  runTurn(p.text, p.info);
}

/**
 * Software echo guard, the embedded fallback when acoustic echo cancellation is not enough:
 * shortly after Nova stops talking, a transcript made mostly of words she just said is her own
 * voice picked up by the mic, not the user.
 */
function echoScore(text) {
  const last = S.lastSpoken;
  if (!last) return null;
  const sinceMs = performance.now() - last.endedAt;
  if (sinceMs > 4000) return null;
  const said = new Set(last.text.toLowerCase().match(/[a-z0-9']+/g) || []);
  const heard = text.toLowerCase().match(/[a-z0-9']+/g) || [];
  if (!heard.length) return null;
  const overlap = heard.filter((w) => said.has(w)).length / heard.length;
  return overlap >= 0.5 ? { overlap: Math.round(overlap * 100) / 100, sinceMs: Math.round(sinceMs) } : null;
}

function resumeListening() {
  // A short tail lets room echo die out before the mic opens again.
  setTimeout(() => {
    if (turn) return;
    ears?.postMessage({ type: 'resume' });
    if (S.state !== 'off') setState('listening');
  }, S.bargeIn ? 0 : VOICE.echoTailMs);
}

function interrupt(reason) {
  if (!turn) return;
  const t = turn;
  t.abort.abort();
  voice?.postMessage({ type: 'cancel' });
  player?.stop();
  if ('speechSynthesis' in self) speechSynthesis.cancel();
  ui.log('sys', `Stopped (${reason}).`);
  telemetry.log('interrupt', { turn: t.id, reason, inState: S.state });
  turn = null;
  if (t.llmDone) finishTurnLog(t, 'interrupted');
}

function reportTurn() {
  if (!turn) return;
  const v2v = turn.firstAudioAt ? turn.firstAudioAt - turn.tEnd : null;
  ui.hud({
    sttMs: turn.sttMs,
    firstTokenMs: turn.firstTokenMs,
    voiceToVoiceMs: v2v,
    tokPerSec: turn.llm?.tokPerSec,
    promptTokPerSec: turn.llm?.promptTokPerSec,
    cached: turn.llm ? `${turn.llm.cachedTokens ?? '–'} reused · ${turn.llm.promptTokens ?? '–'} new` : null,
    rtf: turn.audioMs ? turn.synthMs / turn.audioMs : null,
  });
}

// ---------- self-test hooks ----------

const hooks = {
  /** Synthesize text without playing it; resolves with { pcm, sampleRate, stats }. */
  synth(text) {
    return new Promise((resolve) => {
      const id = `t${Math.random().toString(36).slice(2, 8)}`;
      const prev = voice.onmessage;
      voice.onmessage = (e) => {
        const m = e.data;
        if ((m.type === 'audio' || m.type === 'error') && m.turn === id) { voice.onmessage = prev; resolve(m); }
        else prev(e);
      };
      voice.postMessage({ type: 'speak', text, id: 0, turn: id });
    });
  },
  transcribe(audio16k) {
    return new Promise((resolve) => {
      const id = Math.random().toString(36).slice(2, 8);
      pending.set(`stt:${id}`, (m) => { pending.delete(`stt:${id}`); resolve(m); });
      ears.postMessage({ type: 'transcribe', id, audio: audio16k }, [audio16k.buffer]);
    });
  },
  /** Run a full typed turn and resolve when it has finished speaking. */
  turn(text) {
    return new Promise((resolve) => {
      const id = S.turn + 1;
      pending.set(`turn:${id}`, (t) => { pending.delete(`turn:${id}`); resolve(t); });
      runTurn(text, { source: 'selftest' });
    });
  },
  get brain() { return brain; },
  get hasEars() { return !!S.earsReady; },
  get nativeVoice() { return S.nativeVoice; },
};

// ---------- ears test: your own voice, known sentences ----------
// Loopback audio is clean synthetic speech, so it cannot show how the ears do on a real voice
// and microphone. Here you read fixed sentences; word error is measured against the text.

const EARS_SENTENCES = [
  'Tell me about Albert Einstein.',
  'What is the weather like in Chennai today?',
  'Please remind me to call my sister at six thirty.',
  'Explain the difference between a derivative and an integral.',
  'I would like to order two coffees and a sandwich.',
];

function startEarsTest() {
  if (!S.earsReady || S.state !== 'listening') return;
  S.earsTest = { i: 0, rows: [] };
  telemetry.log('ears_test', { phase: 'start', model: earsChoice().key });
  ui.log('sys', `Ears test: read each sentence aloud at your normal pace (${EARS_SENTENCES.length} sentences). Each one is also run through the other speech models, so the first sentence takes a little longer while they download.`);
  ui.log('sys', `1. “${EARS_SENTENCES[0]}”`);
}

async function earsTestStep(m) {
  const T = S.earsTest;
  const said = EARS_SENTENCES[T.i];
  const mine = earsChoice().key;
  ears.postMessage({ type: 'pause' }); // compare without the mic racing ahead
  ui.log('user', m.text || '(nothing)');
  const row = { [mine]: { wer: wer(said, m.text || ''), ms: m.sttRunMs } };
  telemetry.log('ears_test', { phase: 'sentence', model: mine, i: T.i, wer: row[mine].wer, heard: m.text, said, ms: m.sttRunMs, audioMs: m.audioMs, ...m.level });
  ui.log('sys', 'Comparing with the other speech models…');
  const cmp = await new Promise((resolve) => {
    const id = Math.random().toString(36).slice(2, 8);
    pending.set(`cmp:${id}`, resolve);
    ears.postMessage({ type: 'compare', id, keys: MODELS.ears.map((x) => x.key) });
  });
  for (const r of cmp.results || []) {
    row[r.key] = { wer: wer(said, r.text || ''), ms: r.ms };
    telemetry.log('ears_test', { phase: 'sentence', model: r.key, i: T.i, wer: row[r.key].wer, heard: r.text, said, ms: r.ms, loadMs: r.loadMs, audioMs: m.audioMs });
  }
  if (cmp.error) telemetry.log('error', { where: 'ears_compare', message: cmp.error });
  T.rows.push(row);
  ui.log('sys', Object.entries(row).map(([k, v]) => `${k}: ${Math.round((1 - v.wer) * 100)}% right, ${(v.ms / 1000).toFixed(1)} s`).join(' · '));
  T.i++;
  if (T.i < EARS_SENTENCES.length) {
    ui.log('sys', `${T.i + 1}. “${EARS_SENTENCES[T.i]}”`);
  } else {
    const keys = Object.keys(T.rows[0]);
    const summary = keys.map((k) => {
      const v = T.rows.map((r) => r[k]).filter(Boolean);
      return { model: k, wer: v.reduce((a, x) => a + x.wer, 0) / v.length, ms: v.reduce((a, x) => a + x.ms, 0) / v.length };
    });
    telemetry.log('ears_test', { phase: 'done', summary });
    ui.log('sys', `Ears test done. ${summary.map((x) => `${x.model}: ${Math.round(x.wer * 100)}% word error, ${(x.ms / 1000).toFixed(1)} s`).join(' · ')}`);
    ears.postMessage({ type: 'compare_done' });
    S.earsTest = null;
    telemetry.flush();
  }
  resumeListening();
}

// ---------- self-test: foreground (button) or background (when nobody is talking) ----------
//
// Like a device that runs its diagnostics when idle: after IDLE_MS with no one speaking, the
// self-test runs silently with the microphone still listening. The moment someone speaks (or
// types), it is cancelled and Nova answers. It runs once per build per device, then once a day;
// add ?selftest to the URL to make it due on every visit.

const IDLE_MS = 45000;
const SELFTEST_KEY = 'edgevoice.selftest';
S.lastActivity = performance.now();

function selfTestDue() {
  if (new URLSearchParams(location.search).has('selftest') && !S.selftestDoneThisVisit) return true;
  try {
    const last = JSON.parse(localStorage.getItem(SELFTEST_KEY) || 'null');
    return !last || last.build !== telemetry.build || Date.now() - last.at > 24 * 3600 * 1000;
  } catch { return true; }
}

function startIdleSelfTest() {
  if (S.idleTimer) return;
  S.idleTimer = setInterval(() => {
    const idle = performance.now() - S.lastActivity;
    if (idle < IDLE_MS || S.selftest || turn || S.earsTest || S.state !== 'listening' || document.hidden) return;
    if (!selfTestDue()) return;
    selfTest({ background: true });
  }, 5000);
}

/** Cancel a running self-test and wait until it has let go of the brain and the voice. */
async function stopSelfTest(reason) {
  const st = S.selftest;
  if (!st) return;
  st.abort.abort();
  telemetry.log('selftest', { phase: 'interrupted', reason, background: st.background });
  await st.done.catch(() => {});
}

function selfTest({ background = false } = {}) {
  if (S.selftest || S.state !== 'listening') return;
  const abort = new AbortController();
  const say = background ? () => {} : (line) => ui.log('sys', line); // background: Diagnostics only
  if (!background) {
    ears?.postMessage({ type: 'pause' });
    ui.log('sys', 'Self-test running… (about a minute). Results go to the Diagnostics panel and the log.');
  }
  ui.enableSelfTest(false);
  telemetry.log('selftest', { phase: 'start', background, idleMs: Math.round(performance.now() - S.lastActivity) });
  const done = (async () => {
    try {
      const summary = await runSelfTest(hooks, say, abort.signal);
      ui.hud({ selftest: summary });
      S.selftestDoneThisVisit = true;
      try { localStorage.setItem(SELFTEST_KEY, JSON.stringify({ build: telemetry.build, at: Date.now() })); } catch {}
      if (!background) ui.log('sys', `Self-test done. Session ${telemetry.sid}.`);
    } catch (err) {
      if (err?.name !== 'AbortError') {
        telemetry.log('error', { where: 'selftest', message: String(err?.message || err), stack: String(err?.stack || '').slice(0, 500) });
        if (!background) ui.log('err', `Self-test failed: ${err?.message || err}`);
      }
    } finally {
      telemetry.flush();
      ui.enableSelfTest(true);
      S.selftest = null;
      if (!background) resumeListening();
    }
  })();
  S.selftest = { abort, done, background };
  return done;
}

// ---------- wiring ----------

startWatchers();
ui.init({
  ears: MODELS.ears,
  onEarsTest: startEarsTest,
  onForget: async () => {
    await memory.clearAll();
    telemetry.log('memory_cleared', {});
    ui.log('sys', 'Memory cleared: Nova has forgotten everything you told her.');
    ui.storage(await storageReport(), await memory.stats());
  },
  sid: telemetry.sid,
  debug: DEBUG,
  onStart: start,
  onType: (text) => { if (S.state !== 'off' && S.state !== 'loading') runTurn(text, { source: 'typed' }); },
  onStop: () => { interrupt('stop button'); resumeListening(); },
  onBargeIn: (on) => { S.bargeIn = on; telemetry.log('setting', { bargeIn: on }); ears?.postMessage({ type: on ? 'resume' : (turn ? 'pause' : 'resume') }); },
  onReset: () => { brain?.reset(); ui.log('sys', 'Conversation cleared.'); },
  onSelfTest: selfTest,
  onCopyReport: () => telemetry.report(),
});
telemetry.onEvent((ev) => ui.diag(ev));
telemetry.log('page', { build: telemetry.build, device: probeDevice() });

// Expose for debugging and headless tests.
self.edgevoice = { S, runTurn, onHeard, hooks, telemetry, get brain() { return brain; } };
