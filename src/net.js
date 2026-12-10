// Download with byte progress and a Cache API copy (so later visits load offline).
// Works in workers and the main thread. Reports what it did, for telemetry.
export async function fetchCached(url, { cacheName = 'edgevoice-models-v1', onBytes } = {}) {
  const t0 = performance.now();
  const cache = typeof caches !== 'undefined' ? await caches.open(cacheName).catch(() => null) : null;
  const hit = await cache?.match(url);
  if (hit) {
    const buf = await hit.arrayBuffer();
    onBytes?.(buf.byteLength, buf.byteLength);
    return { buffer: buf, info: { url, bytes: buf.byteLength, ms: performance.now() - t0, cached: true } };
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onBytes?.(n, total || n);
  }
  const buf = new Uint8Array(n);
  let off = 0;
  for (const p of parts) { buf.set(p, off); off += p.length; }
  let stored = false;
  if (cache) { try { await cache.put(url, new Response(buf)); stored = true; } catch { /* quota */ } }
  return { buffer: buf.buffer, info: { url, bytes: n, ms: performance.now() - t0, cached: false, stored } };
}

export const hfUrl = (repo, file, rev = 'main') => `https://huggingface.co/${repo}/resolve/${rev}/${file}`;
