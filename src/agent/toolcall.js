// Tool-call detection and parsing for LFM2.5 output.
// LFM2.5 writes Pythonic calls: <|tool_call_start|>[get_time()]<|tool_call_end|>
// The special tokens may or may not reach us as text, so we accept both, plus a JSON form.

const START = /^\s*(<\|tool_call_start\|>|<tool_call>)?\s*/;

/** Decide from the first characters of a reply whether it is a tool call. null = not sure yet. */
export function looksLikeToolCall(text) {
  const lead = text.trimStart();
  if (!lead) return null;
  // Still inside a start marker that arrived as text?
  if (['<|tool_call_start|>', '<tool_call>'].some((m) => m.startsWith(lead) && lead.length < m.length)) return null;
  const t = text.replace(START, '');
  if (!t) return null;
  return t[0] === '[' || t[0] === '{';
}

/** Parse a complete call. Returns { name, args, raw } or null if not (yet) complete. */
export function parseToolCall(text) {
  const t = text.replace(START, '');
  if (t[0] === '{') {
    const end = matchClose(t, 0, '{', '}');
    if (end < 0) return null;
    try {
      const o = JSON.parse(t.slice(0, end + 1));
      const name = o.name || o.function?.name;
      const args = o.arguments || o.parameters || o.function?.arguments || {};
      return name ? { name, args: typeof args === 'string' ? JSON.parse(args) : args, raw: t.slice(0, end + 1) } : { error: 'no name', raw: t };
    } catch (e) { return { error: 'bad json', raw: t.slice(0, end + 1) }; }
  }
  if (t[0] !== '[') return null;
  const end = matchClose(t, 0, '[', ']');
  if (end < 0) return null;
  const inner = t.slice(1, end).trim();
  const nm = /^([A-Za-z_]\w*)\s*\(/.exec(inner);
  if (!nm) return { error: 'bad call', raw: t.slice(0, end + 1) };
  const close = matchClose(inner, nm[0].length - 1, '(', ')');
  if (close < 0) return { error: 'bad call', raw: t.slice(0, end + 1) };
  try {
    return { name: nm[1], args: parseArgs(inner.slice(nm[0].length, close)), raw: t.slice(0, end + 1) };
  } catch (e) {
    return { error: String(e.message || e), raw: t.slice(0, end + 1) };
  }
}

function matchClose(s, from, open, close) {
  let depth = 0, q = null;
  for (let i = from; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === '\\') i++; else if (c === q) q = null; continue; }
    if (c === '"' || c === "'") q = c;
    else if (c === open) depth++;
    else if (c === close && --depth === 0) return i;
  }
  return -1;
}

/** key=value, key="str", key='str', key=12.5, key=true/false/None. */
function parseArgs(s) {
  const out = {};
  let i = 0;
  const ws = () => { while (/\s|,/.test(s[i] || '')) i++; };
  ws();
  while (i < s.length) {
    const km = /^([A-Za-z_]\w*)\s*=\s*/.exec(s.slice(i));
    if (!km) throw new Error(`bad argument near "${s.slice(i, i + 12)}"`);
    i += km[0].length;
    let v;
    const c = s[i];
    if (c === '"' || c === "'") {
      let j = i + 1, str = '';
      while (j < s.length && s[j] !== c) { if (s[j] === '\\') j++; str += s[j]; j++; }
      v = str; i = j + 1;
    } else {
      const vm = /^[^,]+/.exec(s.slice(i));
      const raw = (vm ? vm[0] : '').trim();
      i += vm ? vm[0].length : 0;
      if (/^-?\d*\.?\d+(e[+-]?\d+)?$/i.test(raw)) v = parseFloat(raw);
      else if (/^(true|false)$/i.test(raw)) v = /^true$/i.test(raw);
      else if (/^(none|null)$/i.test(raw)) v = null;
      else v = raw;
    }
    out[km[1]] = v;
    ws();
  }
  return out;
}
