// Text helpers between the brain and the voice: clean model output and cut it into
// speakable clauses as tokens stream in, so speech starts before the reply is finished.
import { VOICE } from './config.js';

export function cleanForSpeech(s) {
  return s
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[*_#`>~|]+/g, ' ')
    .replace(/\[(.*?)\]\(.*?\)/g, '$1')
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}]/gu, '')
    .replace(/^\s*[-•\d]+[.)]?\s+/gm, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export class ClauseSplitter {
  constructor(onClause) {
    this.onClause = onClause;
    this.buf = '';
    this.count = 0;
  }

  push(delta) {
    this.buf += delta;
    for (;;) {
      const min = this.count === 0 ? VOICE.firstClauseMinChars : VOICE.clauseMinChars;
      const cut = this._findCut(min);
      if (cut < 0) break;
      this._emit(this.buf.slice(0, cut));
      this.buf = this.buf.slice(cut);
    }
  }

  flush() {
    this._emit(this.buf);
    this.buf = '';
  }

  _findCut(min) {
    // Sentence ends always cut; commas, colons and semicolons cut once the clause is long enough.
    const re = /([.!?]+["')\]]?\s)|([,;:]\s)|(\n)/g;
    let m;
    while ((m = re.exec(this.buf))) {
      const end = m.index + m[0].length;
      const isSentence = !!m[1] || !!m[3];
      const clause = this.buf.slice(0, end).trim();
      if (isSentence && clause.length >= 2) return end;
      if (clause.length >= min) return end;
    }
    return -1;
  }

  _emit(raw) {
    const text = cleanForSpeech(raw);
    if (/[a-z0-9]/i.test(text)) {
      this.count++;
      this.onClause(text);
    }
  }
}

// Answers that need no model at all (and that a 135M model would get wrong).
export function fastPath(userText) {
  const t = userText.toLowerCase();
  if (/\bwhat('s| is)? (the )?time\b|\btime is it\b/.test(t)) {
    return `It's ${new Date().toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}.`;
  }
  if (/\bwhat('s| is)? (the |today'?s )?date\b|\bwhat day is (it|today)\b/.test(t)) {
    return `Today is ${new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}.`;
  }
  return null;
}
