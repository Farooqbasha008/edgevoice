// Storage manager: the browser's "flash".
//
// Embedded devices keep firmware and model weights in a protected flash partition that the
// OS never wipes, and they version what they write there. The browser equivalent:
//  - navigator.storage.persist(): asks the browser not to evict this site's data under storage
//    pressure (without it, ~260 MB of models can be silently deleted and re-downloaded);
//  - navigator.storage.estimate(): how much we use and how much is left (our "partition table");
//  - OPFS (Origin Private File System): a private file system, the right place for binary blobs
//    such as saved prompt-cache snapshots. Falls back to the Cache API where OPFS can't write.

const DIR = 'edgevoice';

/** Ask for persistent storage once per session. Returns the browser's answer. */
export async function requestPersistence() {
  const s = navigator.storage;
  if (!s?.persist) return { supported: false, persisted: false };
  try {
    const already = await s.persisted();
    const persisted = already || (await s.persist());
    return { supported: true, persisted, already };
  } catch (err) {
    return { supported: true, persisted: false, error: String(err?.message || err) };
  }
}

/** Usage and quota, in MB, split by store where the browser reports it (Chrome). */
export async function storageReport() {
  const s = navigator.storage;
  if (!s?.estimate) return null;
  try {
    const e = await s.estimate();
    const mb = (x) => (x == null ? null : Math.round((x / 1048576) * 10) / 10);
    const d = e.usageDetails || {};
    return {
      usedMB: mb(e.usage), quotaMB: mb(e.quota),
      cachesMB: mb(d.caches), filesMB: mb(d.fileSystem), indexedDbMB: mb(d.indexedDB),
      persisted: (await s.persisted?.()) ?? null,
    };
  } catch { return null; }
}

// ---------- blob store: OPFS first, Cache API as a fallback ----------

async function opfsDir() {
  const root = await navigator.storage?.getDirectory?.();
  return root ? root.getDirectoryHandle(DIR, { create: true }) : null;
}

const cacheKey = (name) => `${location.origin}/__edgevoice_blob__/${encodeURIComponent(name)}`;

export async function blobPut(name, bytes) {
  try {
    const dir = await opfsDir();
    const fh = await dir?.getFileHandle(name, { create: true });
    if (fh?.createWritable) {
      const w = await fh.createWritable();
      await w.write(bytes);
      await w.close();
      return 'opfs';
    }
  } catch { /* fall through */ }
  const c = await caches.open('edgevoice-blobs-v1');
  await c.put(cacheKey(name), new Response(bytes));
  return 'cache';
}

export async function blobGet(name) {
  try {
    const dir = await opfsDir();
    const fh = await dir?.getFileHandle(name);
    if (fh) return new Uint8Array(await (await fh.getFile()).arrayBuffer());
  } catch { /* not in OPFS */ }
  try {
    const c = await caches.open('edgevoice-blobs-v1');
    const r = await c.match(cacheKey(name));
    if (r) return new Uint8Array(await r.arrayBuffer());
  } catch { /* nothing */ }
  return null;
}

/** Delete blobs whose names start with prefix, except `keep` (old snapshots, like stale firmware). */
export async function blobPrune(prefix, keep) {
  let n = 0;
  try {
    const dir = await opfsDir();
    if (dir?.entries) for await (const [name] of dir.entries()) {
      if (name.startsWith(prefix) && name !== keep) { await dir.removeEntry(name); n++; }
    }
  } catch { /* ignore */ }
  try {
    const c = await caches.open('edgevoice-blobs-v1');
    for (const req of await c.keys()) {
      const name = decodeURIComponent(req.url.split('/__edgevoice_blob__/')[1] || '');
      if (name.startsWith(prefix) && name !== keep) { await c.delete(req); n++; }
    }
  } catch { /* ignore */ }
  return n;
}

/** Short stable hash (FNV-1a) for cache keys. */
export function hashKey(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}
