// One thinking step of the agent, shared by live turns and the test bench, so the bench
// measures exactly what the user gets.
//   1. Gate: which tools are possible for these words (router.js).
//   2. Ask the brain; with no tool possible, tool calls are blocked at the sampler.
//   3. Validate: a call to a tool the gate did not allow is either swapped for the gate's single
//      argument-free choice (asked the time, picked get_date -> get_time) or rejected, and the
//      brain answers again in plain speech. A malformed call is treated the same way.
import { allowedTools, NO_ARGS } from './router.js';

export async function think(brain, userText, { notes = [], onText, signal, record = true } = {}) {
  const allowed = allowedTools(userText);
  const t0 = performance.now();
  let out = await brain.reply(userText, { onText, signal, record, notes, allowTools: allowed.length > 0 });
  let call = out.toolCall;
  let fix = null;
  if (call && !out.aborted) {
    if (!call.error && allowed.includes(call.name)) {
      // fine
    } else if (allowed.length === 1 && NO_ARGS.has(allowed[0])) {
      fix = `swapped ${call.name || call.error} -> ${allowed[0]}`;
      call = { name: allowed[0], args: {}, raw: call.raw };
    } else {
      fix = `rejected ${call.name || call.error}`;
      out = await brain.reply(userText, { onText, signal, record, notes, allowTools: false });
      call = out.toolCall; // always null when tools are blocked
    }
  }
  // Everything it started to say was a repeat of what it said before, so nothing was spoken:
  // try once more with more variety, then fall back to asking, never silence.
  if (!call && !out.aborted && !out.text && out.stats?.stopReason === 'repeat') {
    fix = 'repeat retry';
    out = await brain.reply(userText, { onText, signal, record, notes, allowTools: false, temperature: 0.8 });
    if (!out.text && !out.aborted) {
      const text = 'Sorry, could you put that another way?';
      onText?.(text);
      out = { ...out, text };
      fix = 'repeat fallback';
    }
  }
  return { ...out, toolCall: call, gate: { allowed, fix, ms: performance.now() - t0 } };
}
