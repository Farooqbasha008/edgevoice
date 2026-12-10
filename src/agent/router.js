// Intent gate: which tools are even possible for this utterance.
//
// Embedded assistants never let the model act on a request the system can't recognise
// (Picovoice Rhino returns "not understood"; Home Assistant matches intents before any LLM).
// A 230M model also copies patterns: shown tool calls in its prompt, it called tools for "Hi!".
// So the harness decides cheaply, from words in the request, which tools are allowed:
//   - none allowed  -> tool calls are blocked at the sampler (the model can only talk);
//   - some allowed  -> the model may call one of those, or just talk.
// The model still chooses and phrases; the gate only removes impossible choices.

const RULES = [
  ['get_time', /\b(what('?s| is) the time|what time|time is it|current time|the time now|tell me the time|clock)\b/i],
  ['get_date', /\b(date|what day|which day|day is it|day today|today'?s day|what('?s| is) today)\b/i],
  ['set_timer', /\b(timer|remind|reminder|alarm|count ?down|wake me|in \d+ (seconds?|minutes?|hours?)|after \d+ (seconds?|minutes?|hours?))\b/i],
  ['calculate', /(\d\s*([-+*/x×÷^%]|plus|minus|times|multiplied|divided|over|percent|squared|cubed|to the power)\s*\d?)|\b(square root|percent of|calculate|how much is \d|what('?s| is) \d)/i],
  ['remember', /\b(remember (that|this|my|i)|don'?t forget|make a note|note that|keep in mind|my name is|call me|i live in|i'?m from|i work (at|as)|my (favou?rite|birthday|wife|husband|sister|brother|mother|mom|amma|father|dad|son|daughter|friend|job))\b/i],
  ['recall', /\b(what do you (know|remember)|do you remember|what did i (tell|say)|what('?s| is) my|who am i|remind me what|what are my)\b/i],
  ['forget', /\b(forget|delete|erase|remove) (that|this|it|my|what|about|everything)\b/i],
];

export function allowedTools(text) {
  const t = String(text || '');
  const names = RULES.filter(([, re]) => re.test(t)).map(([name]) => name);
  // "Forget my favourite colour" mentions a fact but asks to delete it.
  return names.includes('forget') ? names.filter((n) => n !== 'remember') : names;
}

/** Tools that need no arguments: if the model picks a wrong one, the gate's single choice is safe. */
export const NO_ARGS = new Set(['get_time', 'get_date', 'recall']);
