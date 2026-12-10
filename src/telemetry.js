// Flight recorder. Every stage reports structured events; they are shown in the Diagnostics
// panel and sent in small batches to /api/log, where they land in the Vercel runtime logs.
// Default: numbers only (timings, sizes, device facts). Spoken text is included only with
// ?debug in the URL or in the self-test (which speaks fixed sentences).
const params = new URLSearchParams(location.search);
const OFF = params.has('notelemetry');
export const DEBUG = params.has('debug') || params.has('selftest');

const sid = (crypto.randomUUID?.() || String(Math.random()).slice(2)).slice(0, 8);
const t0 = performance.now();
const queue = [];
const listeners = new Set();
let timer = null;
let seq = 0;

export const telemetry = {
  sid,
  build: typeof __BUILD__ !== 'undefined' ? __BUILD__ : 'dev',
  enabled: !OFF,
  history: [],

  /** Record an event. `data` should be numbers and short strings. */
  log(type, data = {}) {
    const ev = { n: seq++, t: Math.round(performance.now() - t0), type, ...round(data) };
    this.history.push(ev);
    if (this.history.length > 500) this.history.shift();
    for (const fn of listeners) fn(ev);
    if (!this.enabled) return ev;
    queue.push(ev);
    if (type === 'error' || queue.length >= 40) this.flush();
    else if (!timer) timer = setTimeout(() => this.flush(), 3000);
    return ev;
  },

  /** Text is only attached when debugging. */
  text(s) { return DEBUG ? String(s).slice(0, 300) : undefined; },

  onEvent(fn) { listeners.add(fn); return () => listeners.delete(fn); },

  flush(beacon = false) {
    clearTimeout(timer);
    timer = null;
    if (!queue.length) return;
    const body = JSON.stringify({ sid, build: this.build, events: queue.splice(0, queue.length) });
    try {
      if (beacon && navigator.sendBeacon) navigator.sendBeacon('/api/log', new Blob([body], { type: 'application/json' }));
      else fetch('/api/log', { method: 'POST', headers: { 'content-type': 'application/json' }, body, keepalive: body.length < 60000 }).catch(() => {});
    } catch { /* never let telemetry break the app */ }
  },

  report() {
    return JSON.stringify({ sid, build: this.build, url: location.href, events: this.history }, null, 1);
  },
};

// Keep ~3 significant digits: 1234.5 → 1234.5, 0.01234 → 0.0123 (ratios like RTF stay readable).
const num = (v) => (Number.isInteger(v) || !isFinite(v) ? v : Math.abs(v) >= 100 ? Math.round(v * 10) / 10 : Number(v.toPrecision(3)));

function round(obj) {
  const out = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined) continue;
    if (typeof v === 'number') out[k] = num(v);
    else if (v && typeof v === 'object' && !Array.isArray(v)) out[k] = round(v);
    else if (Array.isArray(v)) out[k] = v.slice(0, 30).map((x) => (x && typeof x === 'object' ? round(x) : typeof x === 'number' ? num(x) : x));
    else out[k] = v;
  }
  return out;
}

// ---------- device probe ----------

const wasmFeature = (bytes) => { try { return WebAssembly.validate(new Uint8Array(bytes)); } catch { return false; } };
const WASM = {
  simd: [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11],
  relaxedSimd: [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11],
  threads: [0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 5, 4, 1, 3, 1, 1, 10, 11, 1, 9, 0, 65, 0, 254, 16, 2, 0, 26, 11],
};

export function probeDevice() {
  const nav = navigator;
  return {
    ua: nav.userAgent.slice(0, 200),
    cores: nav.hardwareConcurrency,
    memGB: nav.deviceMemory,
    isolated: self.crossOriginIsolated,
    simd: wasmFeature(WASM.simd),
    relaxedSimd: wasmFeature(WASM.relaxedSimd),
    threads: wasmFeature(WASM.threads) && typeof SharedArrayBuffer !== 'undefined',
    webgpu: 'gpu' in nav,
    net: nav.connection?.effectiveType,
    downlinkMbps: nav.connection?.downlink,
    screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
    lang: nav.language,
  };
}

// ---------- background watchers ----------

export function startWatchers() {
  addEventListener('error', (e) => telemetry.log('error', { where: 'window', message: String(e.message).slice(0, 300), src: e.filename?.split('/').pop(), line: e.lineno }));
  addEventListener('unhandledrejection', (e) => telemetry.log('error', { where: 'promise', message: String(e.reason?.message || e.reason).slice(0, 300) }));
  addEventListener('pagehide', () => telemetry.flush(true));
  document.addEventListener('visibilitychange', () => {
    telemetry.log('visibility', { state: document.visibilityState });
    if (document.visibilityState === 'hidden') telemetry.flush(true);
  });

  // Main-thread stalls (> 50 ms) hurt audio scheduling and UI; summarise them every 10 s.
  let longCount = 0;
  let longMs = 0;
  let longMax = 0;
  try {
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) { longCount++; longMs += e.duration; longMax = Math.max(longMax, e.duration); }
    }).observe({ type: 'longtask', buffered: true });
  } catch { /* not supported */ }

  setInterval(() => {
    const mem = performance.memory;
    if (longCount || mem) {
      telemetry.log('vitals', {
        longTasks: longCount, longTaskMs: longMs, longTaskMaxMs: longMax,
        heapMB: mem ? mem.usedJSHeapSize / 1e6 : undefined,
      });
      longCount = 0; longMs = 0; longMax = 0;
    }
  }, 10000);
}
