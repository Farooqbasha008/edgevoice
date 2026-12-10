// What the ears heard, checked before the brain sees it. Garbage in means garbage out, so the
// input stage gets fixed first:
//   - unfinished sentences ("What are the") wait for the rest instead of being answered;
//   - recognition loops ("X. X. X. X.") are collapsed to one sentence;
//   - clips that are almost certainly noise get "sorry, I didn't catch that" instead of a guess.

// A sentence ending in one of these words was cut off at a pause ("what are the", "tell me about").
const DANGLING = new Set(('a an the and or but so to of for with about from into on in at by is are was were be am ' +
  'what which who whom whose where when why how if because than that this these those my your our their his her its ' +
  'i we you they he she it can could would should will do does did not like as um uh er').split(' '));

/** True when the transcript stops at a word that can't end a sentence (and has no full stop). */
// Words no English sentence ends with, even when the speech model adds a full stop anyway
// ("In conclusion on.").
const NEVER_LAST = new Set('a an the of to on in at about and or with for from my your our their'.split(' '));

export function looksUnfinished(text) {
  const t = String(text || '').trim();
  if (!t) return false;
  const last = (t.toLowerCase().replace(/[.!?"')\]]+$/, '').match(/[a-z']+$/) || [''])[0];
  if (NEVER_LAST.has(last)) return true;
  if (/[.!?]["')\]]*$/.test(t)) return false;
  return DANGLING.has(last);
}

const normS = (s) => s.toLowerCase().replace(/[^a-z0-9 ]+/g, '').replace(/\s+/g, ' ').trim();

/** "I don't know. I don't know. I don't know." -> "I don't know." (speech models can loop). */
export function collapseRepeats(text) {
  const parts = String(text || '').match(/[^.!?]+[.!?]*/g) || [];
  const out = [];
  const seen = new Set();
  let dropped = 0;
  for (const p of parts) {
    const k = normS(p);
    if (!k) continue;
    if (seen.has(k)) { dropped++; continue; }
    seen.add(k);
    out.push(p.trim());
  }
  return { text: out.join(' '), dropped };
}

// Short replies that are perfectly meaningful on their own.
const SHORT_OK = /^(yes|yeah|yep|no|nope|ok(ay)?|sure|thanks?|thank you|hi|hello|hey|bye|good( (morning|night|evening|afternoon))?|stop|wait|go on|continue|really|why|how|what|cool|great|nice|right|correct)\b/i;

/**
 * Likely noise rather than a request: very quiet (the clip needed heavy boosting) and only a
 * couple of words that aren't a normal short reply. Better to ask again than to guess.
 */
export function needsClarify(text, level = {}) {
  const words = (String(text).match(/[a-z0-9']+/gi) || []).length;
  if (!words) return true;
  const quiet = typeof level.rmsDb === 'number' && level.rmsDb < -38;
  return quiet && words <= 3 && !SHORT_OK.test(text.trim());
}
