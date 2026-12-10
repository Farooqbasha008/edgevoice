// Long-term memory, in the browser's IndexedDB (stays on this device; never sent anywhere).
//
// Agent-memory tiers (CoALA) mapped onto the harness:
//   procedural  persona card + tools        fixed prompt, KV-cached and hibernated
//   working     last few turns              the context window ("RAM")
//   semantic    facts the user told Nova    `facts` store, recalled by keyword ("disk")
//   episodic    dated log of turns          `episodes` store, a ring buffer of the last 300
// A 230M model cannot manage its own memory (MemGPT style), so the harness does the paging:
// before each turn it looks up matching facts and hands them to the model with the question.

const DB = 'edgevoice-memory';
const EPISODE_CAP = 300; // ring buffer: oldest entries are dropped, like a fixed log partition
const STOP = new Set('a an the is are was were be been am i me my mine you your yours we our it its this that these those of to in on at for with and or but if so do does did what whats which who whom how when where why can could would should will shall about tell know remember please just really also there their they them he she his her him have has had not no yes than then from by as into up out over some any all'.split(' '));

// ---------- tiny IndexedDB wrapper, with an in-memory fallback (private mode, tests) ----------

let dbp = null;
const mem = { facts: new Map(), episodes: new Map() };
let seq = 0;

function open() {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  if (!dbp) {
    dbp = new Promise((resolve) => {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        db.createObjectStore('facts', { keyPath: 'id', autoIncrement: true });
        db.createObjectStore('episodes', { keyPath: 'id', autoIncrement: true });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    });
  }
  return dbp;
}

async function tx(store, mode, fn) {
  const db = await open();
  if (!db) return fn(null, mem[store]);
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode);
    const s = t.objectStore(store);
    let out;
    Promise.resolve(fn(s, null)).then((v) => { out = v; });
    t.oncomplete = () => resolve(out);
    t.onerror = () => reject(t.error);
  });
}

const reqP = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

async function all(store) {
  return tx(store, 'readonly', (s, m) => (s ? reqP(s.getAll()) : [...m.values()]));
}

// ---------- keyword retrieval (no embedding model: 0 MB) ----------

export function terms(text) {
  return String(text).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').replace(/'s\b/g, '').split(/\s+/)
    .filter((w) => w.length > 1 && !STOP.has(w))
    .map((w) => (w.length > 4 && w.endsWith('s') ? w.slice(0, -1) : w));
}

/** Score facts against a query: shared terms, rarer terms weigh more (an IDF-like weight). */
export function rank(facts, query, k = 3) {
  const q = new Set(terms(query));
  if (!q.size) return [];
  const df = new Map();
  const ft = facts.map((f) => { const t = new Set(terms(f.text)); t.forEach((w) => df.set(w, (df.get(w) || 0) + 1)); return t; });
  return facts
    .map((f, i) => {
      let score = 0;
      q.forEach((w) => { if (ft[i].has(w)) score += 1 / Math.log(2 + df.get(w)); });
      return { f, score };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score || b.f.created - a.f.created)
    .slice(0, k)
    .map((x) => x.f);
}

// ---------- public API ----------

export const memory = {
  async addFact(text) {
    const clean = String(text || '').trim().slice(0, 200);
    if (!clean) return null;
    const facts = await all('facts');
    const dup = facts.find((f) => f.text.toLowerCase() === clean.toLowerCase());
    if (dup) return dup;
    const rec = { text: clean, created: Date.now(), uses: 0 };
    await tx('facts', 'readwrite', (s, m) => (s ? reqP(s.add(rec)) : m.set(++seq, { ...rec, id: seq })));
    return rec;
  },

  async facts() { return all('facts'); },

  /** Facts relevant to a question; with no query, the most recent ones. */
  async recall(query, k = 3) {
    const facts = await all('facts');
    if (!query || !terms(query).length) return facts.sort((a, b) => b.created - a.created).slice(0, k);
    return rank(facts, query, k);
  },

  /** Delete facts matching the query (at most 3). Returns what was removed. */
  async forget(query) {
    const hits = rank(await all('facts'), query, 3);
    await tx('facts', 'readwrite', (s, m) => Promise.all(hits.map((f) => (s ? reqP(s.delete(f.id)) : m.delete(f.id)))));
    return hits;
  },

  async logEpisode(user, reply, extra = {}) {
    if (!user && !reply) return;
    await tx('episodes', 'readwrite', async (s, m) => {
      const rec = { ts: Date.now(), user: String(user).slice(0, 500), reply: String(reply).slice(0, 500), ...extra };
      if (!s) { m.set(++seq, { ...rec, id: seq }); while (m.size > EPISODE_CAP) m.delete(m.keys().next().value); return; }
      await reqP(s.add(rec));
      const n = await reqP(s.count());
      if (n > EPISODE_CAP) {
        // Drop the oldest entries (lowest keys) to keep the ring at its cap.
        const keys = await reqP(s.getAllKeys(null, n - EPISODE_CAP));
        await Promise.all(keys.map((key) => reqP(s.delete(key))));
      }
    });
  },

  async stats() {
    const [f, e] = await Promise.all([all('facts'), all('episodes')]);
    return { facts: f.length, episodes: e.length };
  },

  async clearAll() {
    await tx('facts', 'readwrite', (s, m) => (s ? reqP(s.clear()) : m.clear()));
    await tx('episodes', 'readwrite', (s, m) => (s ? reqP(s.clear()) : m.clear()));
  },
};

/** Turn a stored third-person fact into words Nova can say to the user. */
export function spoken(fact) {
  return fact
    .replace(/\bthe user's\b/gi, 'your')
    .replace(/\bthe user is\b/gi, 'you are')
    .replace(/\bthe user has\b/gi, 'you have')
    .replace(/\bthe user (\w+?)(ches|shes|xes|sses)\b/gi, (_, a, b) => `you ${a}${b.slice(0, -2)}`)
    .replace(/\bthe user (\w+?)ies\b/gi, 'you $1y')
    .replace(/\bthe user (\w+?[^s])s\b/gi, 'you $1')
    .replace(/\bthe user\b/gi, 'you')
    .replace(/\.$/, '');
}
