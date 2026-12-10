// Orchestrator: wires ears → brain → voice and keeps the turn state machine.
// States: off → loading → listening → hearing → thinking → speaking → listening …
// Every stage reports to telemetry, so a slow or broken turn can be traced to its cause.
import { Brain } from './brain.js';
import { Player } from './audio/player.js';
import { ClauseSplitter } from './text.js';
import { instantReply } from './instant.js';
import { BRAIN, BRAIN_MODES, MODELS, THREADS, UPGRADE, VAD, VOICE } from './config.js';
import { ui } from './ui.js';
import { DEBUG, probeDevice, startWatchers, telemetry } from './telemetry.js';
import { runSelfTest } from './selftest.js';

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
    models: { stt: MODELS.stt.id, tts: MODELS.tts.repo, brainMode: ui.selectedBrain() },
    vad: VAD, brainCfg: { ctx: BRAIN.ctx, maxReplyTokens: BRAIN.maxReplyTokens, keepTurns: BRAIN.keepTurns },
  });
  ui.log('sys', `Cores: ${device.cores || '?'} · threads → brain ${THREADS.brain}, ears ${THREADS.ears}, voice ${THREADS.voice} · isolated: ${device.isolated}`);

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

  S.brainMode = BRAIN_MODES.find((m) => m.key === ui.selectedBrain()) || BRAIN_MODES[0];
  const brainKey = S.brainMode.start;
  const brainInfo = MODELS.brains.find((m) => m.key === brainKey) || MODELS.brains[0];
  ui.progressPlan({ ears: MODELS.vad.approxMB + MODELS.stt.approxMB, brain: brainInfo.approxMB, voice: MODELS.tts.approxMB });

  const t0 = performance.now();
  const timed = (name, p) => {
    const ts = performance.now();
    return p.then(
      (v) => { telemetry.log('load', { part: name, ok: true, ms: performance.now() - ts, ...(v || {}) }); return v; },
      (e) => { telemetry.log('load', { part: name, ok: false, ms: performance.now() - ts, error: String(e?.message || e).slice(0, 300) }); throw e; },
    );
  };
  const results = await Promise.allSettled([timed('ears', loadEars()), timed('voice', loadVoice()), timed('brain', loadBrain(brainKey))]);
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
  if (new URLSearchParams(location.search).has('selftest')) await selfTest();
  planUpgrade(results[2].value);
}

// ---------- progressive brain ----------

/**
 * Decide from measured numbers whether this device can afford the bigger brain:
 * decode speed of the small model, device memory, and the network's data-saver hint.
 */
function planUpgrade(info) {
  const target = S.brainMode.upgrade;
  if (!target) return;
  const conn = navigator.connection || {};
  const memGB = navigator.deviceMemory;
  const reasons = [];
  if (!(info?.benchTokPerSec >= UPGRADE.minSmallTokPerSec)) reasons.push(`small brain ${info?.benchTokPerSec?.toFixed?.(1)} tok/s < ${UPGRADE.minSmallTokPerSec}`);
  if (memGB && memGB < UPGRADE.minMemGB) reasons.push(`memory ${memGB} GB < ${UPGRADE.minMemGB}`);
  if (conn.saveData) reasons.push('data saver on');
  if (/(^|-)2g|3g/.test(conn.effectiveType || '')) reasons.push(`slow network ${conn.effectiveType}`);
  telemetry.log('upgrade', { phase: reasons.length ? 'skipped' : 'planned', target, reasons, benchTokPerSec: info?.benchTokPerSec, memGB });
  if (reasons.length) { ui.log('sys', `Staying on the small brain (${reasons.join(', ')}).`); return; }

  const begin = () => {
    // Start downloading only when the user is not mid-turn; the current brain keeps serving.
    if (turn || S.state !== 'listening' || performance.now() - S.stateSince < UPGRADE.idleMs) { setTimeout(begin, 1000); return; }
    const t0 = performance.now();
    const target_ = MODELS.brains.find((m) => m.key === target);
    ui.log('sys', `Downloading a better brain in the background (${target_.approxMB} MB). Keep talking.`);
    ui.progressPlan({ ...ui.currentPlan(), brain: target_.approxMB });
    ui.progressReset('brain');
    telemetry.log('upgrade', { phase: 'download', target });
    brain.prepareUpgrade(target, (loaded, total) => ui.progress('brain-up', 'brain', loaded, total))
      .then((e) => {
        ui.progressDone('brain');
        telemetry.log('upgrade', { phase: 'loaded', target, ms: performance.now() - t0, loadMs: e.loadMs });
        S.upgradeReady = true;
        trySwap();
      })
      .catch((err) => {
        telemetry.log('upgrade', { phase: 'failed', target, error: String(err?.message || err).slice(0, 300) });
        ui.log('err', `Brain upgrade failed, staying on the small one: ${err?.message || err}`);
      });
  };
  setTimeout(begin, UPGRADE.idleMs);
}

/** Swap brains only between turns, never while thinking or speaking. */
async function trySwap() {
  if (!S.upgradeReady || turn || S.state !== 'listening') return;
  S.upgradeReady = false;
  const info = await brain.swapIfReady();
  if (!info) return;
  telemetry.log('upgrade', { phase: 'swapped', ...info });
  ui.hud({ model: info.label, brainThreads: info.threads });
  ui.log('sys', `Upgraded to ${info.label}.`);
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
    ears.postMessage({ type: 'init', port: ch.port2 }, [ch.port2]);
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

async function loadBrain(key) {
  brain = new Brain();
  const info = await brain.load(key, (loaded, total) => ui.progress('brain', 'brain', loaded, total));
  ui.progressDone('brain');
  ui.hud({ brainLoadMs: info.ms, brainThreads: info.threads, model: info.model });
  telemetry.log('brain_bench', { key: info.key, tokPerSec: info.benchTokPerSec, promptTokPerSec: info.benchPromptTokPerSec, primeMs: info.primeMs });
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
    telemetry.log('vad', { event: 'start', inState: S.state });
    if (S.state === 'speaking' || S.state === 'thinking') {
      if (S.bargeIn) interrupt('you started talking');
      else return;
    }
    setState('hearing');
  } else if (m.type === 'speech_discarded') {
    telemetry.log('vad', { event: 'discarded', voicedMs: m.voicedMs });
    if (S.state === 'hearing') setState('listening');
  } else if (m.type === 'speech_end') {
    telemetry.log('vad', { event: 'end', audioMs: m.audioMs, silenceWaitMs: m.silenceWaitMs, backlog: m.backlog });
    if (!S.bargeIn) ears.postMessage({ type: 'pause' }); // half-duplex: deaf while answering
    setState('thinking');
  } else if (m.type === 'transcript') {
    telemetry.log('stt', { ms: m.sttMs, runMs: m.sttRunMs, audioMs: m.audioMs, rtf: m.sttRunMs / Math.max(m.audioMs, 1), chars: m.text.length, text: telemetry.text(m.text) });
    if (!m.text || !/[a-z0-9]/i.test(m.text)) { resumeListening(); return; }
    runTurn(m.text, { tEnd: fromWall(m.tEnd), sttMs: m.sttMs, audioMs: m.audioMs });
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

async function runTurn(userText, { tEnd = performance.now(), sttMs = null, audioMs = null, source = 'voice' } = {}) {
  if (turn) interrupt('new turn');
  const id = ++S.turn;
  turn = {
    id, tEnd, sttMs, speechMs: audioMs, source, sent: 0, got: 0, llmDone: false, firstAudioAt: null, firstClauseAt: null,
    abort: new AbortController(), firstTokenMs: null, clauses: [], gaps: 0, gapMs: 0, synthMs: 0, audioMs: 0,
  };
  ui.log('user', userText);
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

  const instant = instantReply(userText, { lastReply: brain.lastReply() });
  if (instant) {
    bubble.textContent = instant.reply;
    t.firstTokenMs = 0;
    t.instant = instant.intent;
    brain.remember(userText, instant.reply);
    say(instant.reply);
    t.llmDone = true;
    t.replyChars = instant.reply.length;
    t.replyText = instant.reply;
    reportTurn();
    return id;
  }

  const splitter = new ClauseSplitter(say);
  const { text, stats, aborted } = await brain.reply(userText, {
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
  t.replyChars = text.length;
  t.replyText = text;
  if (turn?.id !== id) { finishTurnLog(t, 'interrupted'); return id; }
  if (!aborted) splitter.flush();
  bubble.textContent = text || (aborted ? '…' : '(no reply)');
  t.llmDone = true;
  reportTurn();
  maybeFinishTurn();
  return id;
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
  finishTurnLog(t, 'done');
  pending.get(`turn:${t.id}`)?.(t);
  resumeListening();
}

/** One line per turn with the full timeline, all relative to the moment the user stopped. */
function finishTurnLog(t, outcome) {
  telemetry.log('turn', {
    id: t.id, outcome, source: t.source, instant: t.instant || null, brain: brain?.model?.key,
    speechMs: t.speechMs, sttMs: t.sttMs,
    firstTokenMs: t.firstTokenMs, firstClauseMs: t.firstClauseAt, firstAudioMs: t.firstAudioAt ? t.firstAudioAt - t.tEnd : null,
    endMs: performance.now() - t.tEnd,
    llm: t.llm, replyChars: t.replyChars, reply: telemetry.text(t.replyText || ''),
    tts: { clauses: t.clauses.length, synthMs: t.synthMs, audioMs: t.audioMs, rtf: t.audioMs ? t.synthMs / t.audioMs : null },
    clauses: t.clauses, gaps: t.gaps, gapMs: t.gapMs, nativeVoice: S.nativeVoice,
  });
}

function resumeListening() {
  // A short tail lets room echo die out before the mic opens again.
  setTimeout(() => {
    if (turn) return;
    ears?.postMessage({ type: 'resume' });
    if (S.state !== 'off') setState('listening');
    trySwap();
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

async function selfTest() {
  if (S.state !== 'listening') return;
  ears?.postMessage({ type: 'pause' });
  ui.enableSelfTest(false);
  ui.log('sys', 'Self-test running… (about a minute). Results go to the Diagnostics panel and the log.');
  try {
    const summary = await runSelfTest(hooks, (line) => ui.log('sys', line));
    ui.log('sys', `Self-test done. Session ${telemetry.sid}.`);
    ui.hud({ selftest: summary });
  } catch (err) {
    telemetry.log('error', { where: 'selftest', message: String(err?.message || err), stack: String(err?.stack || '').slice(0, 500) });
    ui.log('err', `Self-test failed: ${err?.message || err}`);
  }
  telemetry.flush();
  ui.enableSelfTest(true);
  resumeListening();
}

// ---------- wiring ----------

startWatchers();
ui.init({
  brains: BRAIN_MODES,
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
self.edgevoice = { S, runTurn, hooks, telemetry, get brain() { return brain; } };
