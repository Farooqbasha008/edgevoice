// Thin DOM layer. No framework: every kilobyte of JavaScript costs parse time on a 2-core laptop.
const $ = (id) => document.getElementById(id);

const LABELS = {
  off: 'Tap start', loading: 'Loading models…', listening: 'Listening', hearing: 'Hearing you…',
  thinking: 'Thinking…', speaking: 'Speaking',
};

const fmtMs = (v) => (v == null ? '–' : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);
const fmtNum = (v, d = 1) => (v == null || !isFinite(v) ? '–' : v.toFixed(d));

const progressFiles = {}; // key → {group, loaded, total}
let plan = {};

export const ui = {
  init({ ears, onEarsTest, onForget, sid, debug, onStart, onType, onStop, onBargeIn, onReset, onSelfTest, onCopyReport }) {
    $('sid').textContent = sid;
    if (debug) $('sid').textContent += ' · debug';
    $('selftest').onclick = onSelfTest;
    $('copyreport').onclick = async () => {
      const text = onCopyReport();
      try { await navigator.clipboard.writeText(text); $('copyreport').textContent = 'Copied'; }
      catch { const blob = new Blob([text], { type: 'application/json' }); const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `edgevoice-${sid}.json`; a.click(); }
      setTimeout(() => { $('copyreport').textContent = 'Copy report'; }, 1500);
    };
    const sel = $('ears');
    for (const m of ears) sel.add(new Option(m.label, m.key));
    try { const saved = localStorage.getItem('edgevoice.ears'); if (saved && ears.some((m) => m.key === saved)) sel.value = saved; } catch {}
    sel.onchange = () => { try { localStorage.setItem('edgevoice.ears', sel.value); } catch {} };
    $('earstest').onclick = onEarsTest;
    $('forget').onclick = () => { if (confirm('Delete everything Nova remembers about you on this device?')) onForget(); };
    $('start').onclick = onStart;
    $('stop').onclick = onStop;
    $('reset').onclick = onReset;
    $('barge').onchange = (e) => onBargeIn(e.target.checked);
    $('typeform').onsubmit = (e) => {
      e.preventDefault();
      const v = $('typein').value.trim();
      if (v) { onType(v); $('typein').value = ''; }
    };
    if (!self.crossOriginIsolated) {
      this.log('err', 'This page is not cross-origin isolated, so the brain runs on one thread (slower). Check the hosting headers.');
    }
  },

  selectedEars() { return $('ears').value; },

  storage(r, m) {
    const parts = [];
    if (r) parts.push(`${r.usedMB ?? '?'} MB used of ${r.quotaMB ? Math.round(r.quotaMB / 1024) + ' GB' : '?'}`, r.persisted ? 'protected from eviction' : 'not protected (browser may clear it)');
    if (m) parts.push(`memory: ${m.facts} facts, ${m.episodes} past turns`);
    $('storage').textContent = `Storage: ${parts.join(' · ') || 'unavailable'}`;
  },

  enableEarsTest(on) { $('earstest').disabled = !on; },

  lockStart(on) {
    $('start').disabled = on;
    $('ears').disabled = on;
    $('setup').hidden = on;
  },

  enableSelfTest(on) { $('selftest').disabled = !on; },

  /** One line per telemetry event in the Diagnostics panel. */
  diag(ev) {
    const box = $('diag');
    if (!box) return;
    const { n, t, type, ...rest } = ev;
    const line = document.createElement('div');
    line.className = type === 'error' ? 'd err' : 'd';
    line.textContent = `${(t / 1000).toFixed(1).padStart(6)}s ${type.padEnd(14)} ${JSON.stringify(rest).slice(0, 400)}`;
    box.append(line);
    while (box.childElementCount > 300) box.firstElementChild.remove();
    box.scrollTop = box.scrollHeight;
  },

  enableTyping(on) { $('typein').disabled = !on; $('send').disabled = !on; },

  state(s) {
    document.body.dataset.state = s;
    $('status').textContent = LABELS[s] || s;
  },

  log(kind, text) {
    const el = document.createElement('div');
    el.className = `msg ${kind}`;
    el.textContent = text;
    const box = $('log');
    box.append(el);
    box.scrollTop = box.scrollHeight;
    return el;
  },

  scroll() { const box = $('log'); box.scrollTop = box.scrollHeight; },

  progressPlan(p) { plan = p; $('progress').hidden = false; this._renderProgress(); },
  currentPlan() { return { ...plan }; },
  progressReset(group) { for (const k of Object.keys(progressFiles)) if (progressFiles[k].group === group) delete progressFiles[k]; this._renderProgress(); },

  progress(key, group, loaded, total) {
    progressFiles[key] = { group, loaded, total };
    this._renderProgress();
  },

  progressDone(group) {
    progressFiles[`${group}:done`] = { group, done: true };
    this._renderProgress();
  },

  _renderProgress() {
    for (const group of Object.keys(plan)) {
      const files = Object.values(progressFiles).filter((f) => f.group === group);
      const done = files.some((f) => f.done);
      const loaded = files.reduce((a, f) => a + (f.loaded || 0), 0);
      const total = files.reduce((a, f) => a + (f.total || 0), 0);
      const pct = done ? 100 : total ? Math.min(99, (loaded / total) * 100) : 0;
      const row = $(`p-${group}`);
      if (!row) continue;
      row.querySelector('i').style.width = `${pct}%`;
      row.querySelector('em').textContent = done ? 'ready' : total ? `${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB` : `~${plan[group]} MB`;
    }
  },

  hud(v) {
    const set = (id, text) => { const el = $(id); if (el) el.textContent = text; };
    if ('voiceToVoiceMs' in v) set('h-v2v', fmtMs(v.voiceToVoiceMs));
    if ('sttMs' in v) set('h-stt', fmtMs(v.sttMs));
    if ('firstTokenMs' in v) set('h-ftt', fmtMs(v.firstTokenMs));
    if ('tokPerSec' in v) set('h-tps', fmtNum(v.tokPerSec));
    if ('promptTokPerSec' in v) set('h-pps', fmtNum(v.promptTokPerSec, 0));
    if ('rtf' in v) set('h-rtf', fmtNum(v.rtf, 2));
    if ('cached' in v && v.cached) set('h-cache', v.cached);
    if ('model' in v) set('h-model', `${v.model} · ${v.brainThreads} thr`);
    if ('brainLoadMs' in v) set('h-load', fmtMs(v.brainLoadMs));
    if (v.selftest) {
      const r = v.selftest;
      set('h-self', `voice ${fmtNum(r.ttsXRealtime, 0)}× RT · ears WER ${r.sttWer == null ? '–' : Math.round(r.sttWer * 100) + '%'} · brain test ${r.benchPassed ?? '–'}/${r.benchTotal ?? '–'} · first sound ${fmtMs(r.turnFirstAudioMs)}`);
    }
  },
};
