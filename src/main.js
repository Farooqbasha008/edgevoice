// Orchestrator: wires ears → brain → voice and keeps the turn state machine.
// States: off → loading → listening → hearing → thinking → speaking → listening …
import { Brain } from './brain.js';
import { Player } from './audio/player.js';
import { ClauseSplitter, fastPath } from './text.js';
import { MODELS, THREADS, VOICE } from './config.js';
import { ui } from './ui.js';

const S = { state: 'off', bargeIn: false, nativeVoice: false, turn: 0 };
let ctx, player, ears, voice, brain, micStream;
let turn = null; // per-turn bookkeeping

function setState(s) { S.state = s; ui.state(s); }

// ---------- loading ----------

async function start() {
  ui.lockStart(true);
  setState('loading');
  ui.log('sys', `Cores: ${navigator.hardwareConcurrency || '?'} · threads → brain ${THREADS.brain}, ears ${THREADS.ears}, voice ${THREADS.voice} · isolated: ${self.crossOriginIsolated}`);

  // The AudioContext must be created inside the click handler (autoplay rules, iOS).
  ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.resume();
  player = new Player(ctx);
  player.onFirstAudio = (at) => { if (turn && !turn.firstAudioAt) { turn.firstAudioAt = at; reportTurn(); } };
  player.onIdle = () => maybeFinishTurn();

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (err) {
    ui.log('err', `Microphone blocked (${err.name}). You can still type below.`);
  }

  const brainKey = ui.selectedBrain();
  const brainInfo = MODELS.brains.find((m) => m.key === brainKey) || MODELS.brains[0];
  ui.progressPlan({ ears: MODELS.vad.approxMB + MODELS.stt.approxMB, brain: brainInfo.approxMB, voice: MODELS.tts.approxMB });

  const t0 = performance.now();
  const results = await Promise.allSettled([loadEars(), loadVoice(), loadBrain(brainKey)]);
  results.forEach((r, i) => { if (r.status === 'rejected') ui.log('err', `${['Ears', 'Voice', 'Brain'][i]} failed: ${r.reason?.message || r.reason}`); });
  if (results[2].status === 'rejected') { setState('off'); ui.lockStart(false); return; }
  if (results[1].status === 'rejected') { S.nativeVoice = true; ui.log('sys', 'Using the browser’s built-in voice instead.'); }
  ui.log('sys', `Ready in ${((performance.now() - t0) / 1000).toFixed(1)} s. ${micStream && results[0].status === 'fulfilled' ? 'Just start talking.' : 'Type a message below.'}`);
  ui.enableTyping(true);
  setState('listening');
  if (micStream && results[0].status === 'fulfilled') await startMic();
}

function loadEars() {
  return new Promise((resolve, reject) => {
    ears = new Worker(new URL('./workers/ears.worker.js', import.meta.url), { type: 'module' });
    ears.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress') ui.progress(`ears:${m.stage}:${m.file}`, 'ears', m.loaded, m.total);
      else if (m.type === 'ready') { ui.progressDone('ears'); ui.hud({ earsLoadMs: m.ms }); resolve(); }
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
      else if (m.type === 'ready') { ui.progressDone('voice'); ui.hud({ voiceLoadMs: m.ms }); resolve(); }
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
    if (S.state === 'speaking' || S.state === 'thinking') {
      if (S.bargeIn) interrupt('you started talking');
      else return;
    }
    setState('hearing');
  } else if (m.type === 'speech_discarded') {
    if (S.state === 'hearing') setState('listening');
  } else if (m.type === 'speech_end') {
    if (!S.bargeIn) ears.postMessage({ type: 'pause' }); // half-duplex: deaf while answering
    setState('thinking');
  } else if (m.type === 'transcript') {
    if (!m.text || !/[a-z0-9]/i.test(m.text)) { resumeListening(); return; }
    runTurn(m.text, { tEnd: m.tEnd, sttMs: m.sttMs });
  } else if (m.type === 'vad_ok') {
    console.info(`[ears] VAD running, silence prob ${m.silenceProb.toFixed(3)}`);
  } else if (m.type === 'error') {
    ui.log('err', `Ears: ${m.message}`);
  }
}

// ---------- a turn ----------

async function runTurn(userText, { tEnd = performance.now(), sttMs = null } = {}) {
  if (turn) interrupt('new turn');
  const id = ++S.turn;
  turn = { id, tEnd, sttMs, sent: 0, got: 0, llmDone: false, firstAudioAt: null, abort: new AbortController(), firstTokenMs: null };
  ui.log('user', userText);
  setState('thinking');
  player.beginTurn();
  const bubble = ui.log('agent', '');

  const say = (clause) => {
    if (S.nativeVoice) return speakNative(clause, id);
    turn.sent++;
    voice.postMessage({ type: 'speak', text: clause, id: turn.sent, turn: id });
  };

  const instant = fastPath(userText);
  if (instant) {
    bubble.textContent = instant;
    turn.firstTokenMs = 0;
    say(instant);
    turn.llmDone = true;
    reportTurn();
    return;
  }

  const splitter = new ClauseSplitter(say);
  const { text, stats, aborted } = await brain.reply(userText, {
    signal: turn.abort.signal,
    onText: (d) => {
      if (turn?.id !== id) return;
      if (turn.firstTokenMs === null) turn.firstTokenMs = performance.now() - turn.tEnd;
      bubble.textContent += d;
      ui.scroll();
      splitter.push(d);
    },
  });
  if (turn?.id !== id) return;
  if (!aborted) splitter.flush();
  bubble.textContent = text || (aborted ? '…' : '(no reply)');
  turn.llmDone = true;
  turn.llm = stats;
  reportTurn();
  maybeFinishTurn();
}

function onVoice(m) {
  if (m.type === 'audio') {
    if (!turn || m.turn !== turn.id) return;
    turn.got++;
    if (S.state !== 'speaking') setState('speaking');
    turn.synthMs = (turn.synthMs || 0) + m.synthMs;
    turn.audioMs = (turn.audioMs || 0) + (m.pcm.length / m.sampleRate) * 1000;
    player.enqueue(m.pcm, m.sampleRate);
  } else if (m.type === 'error') {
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
  turn = null;
  resumeListening();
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
  turn.abort.abort();
  voice?.postMessage({ type: 'cancel' });
  player?.stop();
  if ('speechSynthesis' in self) speechSynthesis.cancel();
  ui.log('sys', `Stopped (${reason}).`);
  turn = null;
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

// ---------- wiring ----------

ui.init({
  brains: MODELS.brains,
  onStart: start,
  onType: (text) => { if (S.state !== 'off' && S.state !== 'loading') runTurn(text); },
  onStop: () => { interrupt('stop button'); resumeListening(); },
  onBargeIn: (on) => { S.bargeIn = on; ears?.postMessage({ type: on ? 'resume' : (turn ? 'pause' : 'resume') }); },
  onReset: () => { brain?.reset(); ui.log('sys', 'Conversation cleared.'); },
});

// Expose for debugging and headless tests.
self.edgevoice = { S, runTurn, get brain() { return brain; } };
