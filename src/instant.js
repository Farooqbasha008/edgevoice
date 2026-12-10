// Instant layer (0 MB, 0 ms): the embedded-device pattern of answering known requests
// deterministically and only sending open-ended ones to the language model.
// A rule fires only when it matches the whole (short) utterance, so "hi, can you explain
// photosynthesis?" still goes to the brain.

const pick = (list) => list[Math.floor(Math.random() * list.length)];

function normalise(text) {
  return text
    .toLowerCase()
    .replace(/['']/g, "'")
    .replace(/[^a-z0-9' ]+/g, ' ')
    .replace(/\b(um+|uh+|erm|hey nova|nova|please|okay|ok|so|well)\b/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

const RULES = [
  {
    intent: 'time',
    re: /^(what('s| is)? (the )?time( is it)?( now)?|what time is it( now)?|time|tell me the time)$/,
    say: () => `It's ${new Date().toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}.`,
  },
  {
    intent: 'date',
    re: /^(what('s| is)? (the |today's )?date( today)?|what day is (it|today)|what's today|today's date)$/,
    say: () => `Today is ${new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}.`,
  },
  {
    intent: 'greeting',
    re: /^(hi|hello|hey|hiya|howdy|yo|good (morning|afternoon|evening))( there| again)?$/,
    say: () => pick(['Hi! What would you like to talk about?', 'Hello! How can I help?', "Hey there! What's on your mind?"]),
  },
  {
    intent: 'how_are_you',
    re: /^((hi |hello |hey )?(how are you( doing)?( today)?|how's it going|how are things|what's up|how do you do))$/,
    say: () => pick(["I'm doing well, thanks for asking. How about you?", 'All good here! How are you doing?']),
  },
  {
    intent: 'identity',
    re: /^(who are you|what('s| is) your name|what are you|are you (a robot|an ai|human))$/,
    say: () => "I'm Nova, a small voice assistant that runs entirely on this device. Nothing you say leaves it.",
  },
  {
    intent: 'capabilities',
    re: /^(what can you do|what do you do|how can you help( me)?|help)$/,
    say: () => "I can chat, answer simple questions, and tell you the time or date. I'm a small model, so short questions work best.",
  },
  {
    intent: 'thanks',
    re: /^(thanks|thank you|thank you so much|thanks a lot|cool thanks|great thanks|awesome)$/,
    say: () => pick(["You're welcome!", 'Happy to help!', 'Anytime!']),
  },
  {
    intent: 'goodbye',
    re: /^(bye|goodbye|bye bye|see you|see you later|good night|talk to you later)$/,
    say: () => pick(['Goodbye! Talk soon.', 'Bye for now!', 'See you later!']),
  },
  {
    intent: 'repeat',
    re: /^(say that again|repeat that|repeat|come again|what did you say|pardon|sorry what)$/,
    say: (ctx) => ctx.lastReply || "I haven't said anything yet.",
  },
];

/** Returns { intent, reply } when a rule matches the whole utterance, else null. */
export function instantReply(userText, ctx = {}) {
  const t = normalise(userText);
  if (!t || t.split(' ').length > 7) return null;
  for (const r of RULES) if (r.re.test(t)) return { intent: r.intent, reply: r.say(ctx) };
  return null;
}
