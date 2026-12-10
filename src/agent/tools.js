// Tool registry: small, deterministic JavaScript functions the brain can call, the way a
// device exposes its functions to an on-board assistant (the xiaozhi-esp32 / MCP pattern).
// The brain only decides WHICH tool and with WHAT arguments; the exact answer comes from code,
// so a 230M model never has to know the time or do arithmetic itself.
//
// Each tool: { name, description, parameters (JSON schema), run(args, ctx) -> { say, data } }
// (run may be async). `private: true` marks tools whose arguments are personal and must not be
// sent in telemetry unless debug logging is on.
// `say` is spoken directly (no second model pass), which keeps a tool turn as fast as a chat turn.

import { memory, spoken } from './memory.js';

const fmtTime = (d) => d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
const fmtDate = (d) => d.toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' });

// ---------- calculator: a tiny recursive-descent parser (never eval) ----------

function calc(expr) {
  const src = String(expr)
    .toLowerCase()
    .replace(/×|x(?=\s*\d)/g, '*')
    .replace(/÷/g, '/')
    .replace(/(\d)\s*%\s*of\s*/g, '$1/100*')
    .replace(/\bof\b/g, '*')
    .replace(/,/g, '');
  let i = 0;
  const peek = () => { while (src[i] === ' ') i++; return src[i]; };
  const num = () => {
    peek();
    const m = /^\d*\.?\d+(e[+-]?\d+)?/.exec(src.slice(i));
    if (!m) throw new Error(`unexpected "${src.slice(i, i + 8)}"`);
    i += m[0].length;
    return parseFloat(m[0]);
  };
  const atom = () => {
    const c = peek();
    if (c === '(') { i++; const v = sum(); if (peek() !== ')') throw new Error('missing )'); i++; return v; }
    if (c === '-') { i++; return -atom(); }
    if (c === '+') { i++; return atom(); }
    let v = num();
    if (peek() === '%') { i++; v /= 100; }
    return v;
  };
  const pow = () => { const b = atom(); if (peek() === '^' || src.startsWith('**', i)) { i += src[i] === '^' ? 1 : 2; return b ** pow(); } return b; };
  const prod = () => {
    let v = pow();
    for (;;) {
      const c = peek();
      if (c === '*' && src[i + 1] !== '*') { i++; v *= pow(); } else if (c === '/') { i++; v /= pow(); } else return v;
    }
  };
  function sum() {
    let v = prod();
    for (;;) { const c = peek(); if (c === '+') { i++; v += prod(); } else if (c === '-') { i++; v -= prod(); } else return v; }
  }
  const v = sum();
  if (peek() !== undefined) throw new Error(`unexpected "${src.slice(i, i + 8)}"`);
  if (!Number.isFinite(v)) throw new Error('not a finite number');
  return v;
}

function spokenNumber(v) {
  const r = Math.round(v * 1e6) / 1e6;
  return Math.abs(r) >= 1e6 ? r.toLocaleString('en-US') : String(r);
}

// ---------- timers ----------

const timers = new Map();
let timerSeq = 0;

function durationWords(ms) {
  const s = Math.round(ms / 1000);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const part = (n, u) => (n ? `${n} ${u}${n === 1 ? '' : 's'}` : '');
  return [part(h, 'hour'), part(m, 'minute'), part(sec, 'second')].filter(Boolean).join(' and ') || '0 seconds';
}

// ---------- the registry ----------

export const TOOLS = [
  {
    name: 'get_time',
    description: 'Get the current local time.',
    parameters: { type: 'object', properties: {}, required: [] },
    run: () => ({ say: `It's ${fmtTime(new Date())}.` }),
  },
  {
    name: 'get_date',
    description: "Get today's date and day of the week.",
    parameters: { type: 'object', properties: {}, required: [] },
    run: () => ({ say: `Today is ${fmtDate(new Date())}.` }),
  },
  {
    name: 'set_timer',
    description: 'Start a countdown timer or reminder.',
    parameters: {
      type: 'object',
      properties: {
        hours: { type: 'number' },
        minutes: { type: 'number' },
        seconds: { type: 'number' },
        label: { type: 'string', description: 'What the timer is for, if the user said.' },
      },
      required: [],
    },
    run: (a, ctx) => {
      const ms = ((+a.hours || 0) * 3600 + (+a.minutes || 0) * 60 + (+a.seconds || 0)) * 1000;
      if (!(ms > 0)) return { say: 'How long should the timer be?', error: 'no duration' };
      if (ms > 24 * 3600 * 1000) return { say: 'I can only set timers up to 24 hours.', error: 'too long' };
      const id = ++timerSeq;
      const label = a.label ? String(a.label).slice(0, 60) : '';
      if (!ctx?.dryRun) {
        const h = setTimeout(() => { timers.delete(id); ctx?.onTimer?.({ id, label, ms }); }, ms);
        timers.set(id, { h, label, ends: Date.now() + ms });
      }
      return { say: `Okay, ${durationWords(ms)}${label ? ` for ${label}` : ''}, starting now.`, data: { id, ms, label } };
    },
  },
  {
    name: 'calculate',
    description: 'Evaluate an arithmetic expression, for example "23*47" or "15/100*200".',
    parameters: { type: 'object', properties: { expression: { type: 'string' } }, required: ['expression'] },
    run: (a) => {
      try {
        const v = calc(a.expression);
        return { say: `That's ${spokenNumber(v)}.`, data: { value: v } };
      } catch (err) {
        return { say: "Sorry, I couldn't work that out.", error: String(err.message || err) };
      }
    },
  },
];

const join = (xs) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);

TOOLS.push(
  {
    name: 'remember',
    private: true,
    description: 'Save a lasting fact about the user, written in the third person, e.g. "The user\'s name is Sam".',
    parameters: { type: 'object', properties: { fact: { type: 'string' } }, required: ['fact'] },
    run: async (a, ctx) => {
      if (!a.fact) return { say: 'What should I remember?', error: 'no fact' };
      if (!ctx?.dryRun) await memory.addFact(a.fact);
      return { say: "Okay, I'll remember that." };
    },
  },
  {
    name: 'recall',
    private: true,
    description: 'Look up what the user has told you before. Leave query empty to list recent facts.',
    parameters: { type: 'object', properties: { query: { type: 'string' } }, required: [] },
    run: async (a) => {
      const hits = await memory.recall(a.query || '', 3);
      if (!hits.length) return { say: a.query ? "I don't have anything saved about that." : "You haven't asked me to remember anything yet." };
      return { say: `You told me that ${join(hits.map((f) => spoken(f.text)))}.`, data: { n: hits.length } };
    },
  },
  {
    name: 'forget',
    private: true,
    description: 'Delete saved facts about the user that match the query.',
    parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] },
    run: async (a, ctx) => {
      if (ctx?.dryRun) return { say: "Okay, I've forgotten that." };
      const gone = await memory.forget(a.query || '');
      return { say: gone.length ? "Okay, I've forgotten that." : "I didn't have anything saved about that.", data: { n: gone.length } };
    },
  },
);

export const toolByName = (name) => TOOLS.find((t) => t.name === name);

/** Tool list in the format LFM2.5 was trained on ("List of tools: [...]" in the system prompt). */
export function toolListText() {
  return `List of tools: ${JSON.stringify(TOOLS.map(({ name, description, parameters }) => ({ name, description, parameters })))}`;
}

export function activeTimers() {
  return [...timers.values()].map((t) => ({ label: t.label, leftMs: t.ends - Date.now() }));
}

export const _test = { calc, durationWords };
