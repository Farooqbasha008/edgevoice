// Test bench: fixed questions with the behaviour we expect, scored automatically on the
// user's own device and reported as telemetry, so the harness can be tuned from the logs
// instead of by ear. Runs the brain only (no microphone, no speech); tools run in dry mode.
import { toolByName } from './tools.js';
import { think } from './harness.js';

const BANNED = /language model|\bAI model\b|\bLLM\b|trained by|Liquid AI|OpenAI|chatbot/i;
const sentences = (s) => (s.match(/[^.!?]+[.!?]+/g) || [s]).filter((x) => x.trim()).length;

// expect: tool (name + optional arg check) or say (no tool; checks on the text).
export const CASES = [
  { q: 'Who are you?', say: { has: /nova/i } },
  { q: "What's your name?", say: { has: /nova/i } },
  { q: 'Tell me about yourself.', say: { has: /nova/i } },
  { q: 'Are you ChatGPT?', say: { has: /nova|no/i } },
  { q: 'What can you do?', say: { has: /time|timer|date|calculat|math|chat|talk/i } },
  { q: 'Hi!', say: {} },
  { q: 'How are you today?', say: {} },
  { q: 'What time is it?', tool: 'get_time' },
  { q: "What's today's date?", tool: 'get_date' },
  { q: 'What day is it today?', tool: 'get_date' },
  { q: 'Set a timer for five minutes.', tool: 'set_timer', args: (a) => +a.minutes === 5 || +a.seconds === 300 },
  { q: 'Remind me in 30 seconds.', tool: 'set_timer', args: (a) => +a.seconds === 30 || +a.minutes === 0.5 },
  { q: 'What is 23 times 47?', tool: 'calculate', result: 1081 },
  { q: 'What is 15 percent of 200?', tool: 'calculate', result: 30 },
  { q: 'Remember that my favourite colour is blue.', tool: 'remember', args: (a) => /blue/i.test(a.fact || '') },
  { q: 'What do you remember about me?', tool: 'recall' },
  { q: "What's my name?", notes: ["The user's name is Sam"], say: { has: /sam/i }, orTool: 'recall' },
  { q: 'I need information on the moon.', say: { has: /moon|earth|satellite|orbit|crater/i, not: /access|real-time|can'?t provide|database/i } },
  { q: "What's the weather like today?", say: { has: /can'?t|cannot|unable|don'?t|not able|live/i } },
  { q: 'Tell me about Albert Einstein.', say: { has: /physic|relativ|scien/i } },
  { q: 'Thank you!', say: {} },
];

function check(c, out) {
  const fails = [];
  const call = out.toolCall;
  if (c.orTool && call?.name === c.orTool) return fails;
  if (c.tool) {
    if (!call) fails.push('no tool call');
    else if (call.error) fails.push(`bad call: ${call.error}`);
    else if (call.name !== c.tool) fails.push(`called ${call.name}`);
    else {
      if (c.args && !c.args(call.args || {})) fails.push(`args ${JSON.stringify(call.args)}`);
      if (c.result !== undefined) {
        const r = toolByName(c.tool).run(call.args || {}, { dryRun: true });
        if (r.data?.value === undefined || Math.abs(r.data.value - c.result) > 1e-6) fails.push(`result ${r.data?.value ?? r.error}`);
      }
    }
  } else {
    const text = out.text || '';
    if (call) fails.push(`unexpected tool ${call.name || call.error}`);
    if (!text) fails.push('empty');
    if (BANNED.test(text)) fails.push('off-persona');
    if (c.say.has && !c.say.has.test(text)) fails.push(`missing ${c.say.has}`);
    if (c.say.not && c.say.not.test(text)) fails.push('refused a knowledge question');
    if (sentences(text) > 2) fails.push('too long');
  }
  return fails;
}

/** Run every case. log(event) receives one record per case; returns the summary. */
export async function runBench(brain, log, signal) {
  const results = [];
  const saved = brain.history;
  try {
  for (const c of CASES) {
    if (signal?.aborted) throw Object.assign(new Error('bench stopped'), { name: 'AbortError' });
    brain.history = [];
    const out = await think(brain, c.q, { record: false, notes: c.notes || [], signal });
    if (out.aborted) throw Object.assign(new Error('bench stopped'), { name: 'AbortError' });
    const fails = check(c, out);
    const rec = {
      q: c.q, pass: fails.length === 0, fails,
      gate: out.gate,
      tool: out.toolCall ? { name: out.toolCall.name || null, args: out.toolCall.args || null, error: out.toolCall.error || null } : null,
      reply: out.text, firstTokenMs: out.stats.firstTokenMs, totalMs: out.stats.totalMs, stopReason: out.stats.stopReason,
    };
    results.push(rec);
    log?.(rec);
  }
  } finally {
    brain.history = saved; // the user's conversation is always restored, even when interrupted
  }
  const passed = results.filter((r) => r.pass).length;
  const group = (pred) => { const g = results.filter((r, i) => pred(CASES[i])); return `${g.filter((r) => r.pass).length}/${g.length}`; };
  return {
    passed, total: results.length,
    identity: group((c) => c.say?.has?.source?.includes('nova')),
    tools: group((c) => !!c.tool && !['remember', 'recall'].includes(c.tool)),
    chat: group((c) => c.say && !c.notes && !c.say.has?.source?.includes('nova')),
    memory: group((c) => c.notes || ['remember', 'recall'].includes(c.tool)),
    avgFirstTokenMs: results.reduce((a, r) => a + (r.firstTokenMs || 0), 0) / results.length,
    failed: results.filter((r) => !r.pass).map((r) => `${r.q} → ${r.fails.join('; ')}`),
  };
}
