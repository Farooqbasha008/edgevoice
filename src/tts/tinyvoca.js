// tiny-voca-english: 4.5M-parameter TTS (Apache-2.0, oddadmix/tiny-voca-english, based on n4ze3m/tiny-voca).
// Text → dizione phonemizer (pure JS) → one ONNX graph that predicts durations, pitch, voicing,
// energy and filters, and a source-filter synthesizer makes 24 kHz audio. No neural vocoder.
import { Phonemizer } from '../vendor/dizione/engine.js';
import { Model } from '../vendor/dizione/g2p.js';
import * as tables from '../vendor/dizione/tables.js';

// The phonemizer's rule tables are bundled (52 KB); its lexicon and models are downloaded.
const TABLES = import.meta.glob('../vendor/dizione/data/*.txt', { query: '?raw', import: 'default', eager: true });
for (const [path, text] of Object.entries(TABLES)) tables.DATA[path.split('/').pop()] = text;

export const PHONEMIZER_FILES = ['lexicon.tsv', 'align.json', 'g2p.json', 'g2p.npz', 'homographs.json'];

/** Minimal ZIP reader (numpy .npz is a ZIP of .npy files). Handles stored and deflated entries. */
async function readZip(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  let eocd = bytes.length - 22;
  while (eocd >= 0 && view.getUint32(eocd, true) !== 0x06054b50) eocd--;
  if (eocd < 0) throw new Error('npz: not a zip file');
  const count = view.getUint16(eocd + 10, true);
  let at = view.getUint32(eocd + 16, true);
  const out = {};
  for (let i = 0; i < count; i++) {
    const method = view.getUint16(at + 10, true);
    const size = view.getUint32(at + 20, true);
    const nameLen = view.getUint16(at + 28, true);
    const extraLen = view.getUint16(at + 30, true);
    const commentLen = view.getUint16(at + 32, true);
    const local = view.getUint32(at + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + nameLen));
    const dataAt = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    let data = bytes.subarray(dataAt, dataAt + size);
    if (method === 8) {
      const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
      data = new Uint8Array(await new Response(stream).arrayBuffer());
    } else if (method !== 0) throw new Error(`npz: unsupported compression ${method}`);
    out[name] = data;
    at += 46 + nameLen + extraLen + commentLen;
  }
  return out;
}

function parseNpy(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const major = bytes[6];
  const headerLen = major >= 2 ? view.getUint32(8, true) : view.getUint16(8, true);
  const start = (major >= 2 ? 12 : 10) + headerLen;
  const header = new TextDecoder().decode(bytes.subarray(major >= 2 ? 12 : 10, start));
  if (!/'descr':\s*'<f4'/.test(header)) throw new Error(`npy: expected float32, got ${header}`);
  const shape = (header.match(/'shape':\s*\(([^)]*)\)/)[1].match(/\d+/g) || []).map(Number);
  const n = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(n);
  new Uint8Array(data.buffer).set(bytes.subarray(start, start + n * 4)); // copy: source may be unaligned
  return { data, shape };
}

export async function loadNpz(buffer) {
  const files = await readZip(buffer);
  const out = {};
  for (const [name, bytes] of Object.entries(files)) out[name.replace(/\.npy$/, '')] = parseNpy(bytes);
  return out;
}

/** Build the phonemizer from the downloaded files: { 'lexicon.tsv': ArrayBuffer, ... }. */
export async function createPhonemizer(files) {
  const text = (name) => new TextDecoder().decode(files[name]);
  const lexicon = new Map();
  for (const line of text('lexicon.tsv').split('\n')) {
    const cut = line.indexOf('\t');
    if (cut > 0) lexicon.set(line.slice(0, cut), line.slice(cut + 1));
  }
  const weights = await loadNpz(files['g2p.npz']);
  const model = new Model(JSON.parse(text('g2p.json')), (name) => weights[name]);
  const warnings = [];
  const make = (homographs) => new Phonemizer({ lexicon, align: JSON.parse(text('align.json')), model, homographs });
  let phonemizer;
  try {
    phonemizer = make(JSON.parse(text('homographs.json')));
  } catch (err) {
    // Homograph data that does not match the bundled rules must not take the voice down:
    // fall back to the first listed pronunciation, and report it.
    warnings.push(`homographs disabled: ${err.message}`);
    phonemizer = make(null);
  }
  return { phonemizer, warnings, lexiconWords: lexicon.size };
}

/** Phonemize one clause. Returns null when there is nothing to say. Long text is split to fit the model. */
export function phonemize(phonemizer, text, limit = 500) {
  let result;
  try {
    result = phonemizer.phonemize(text);
  } catch (err) {
    if (/nothing to pronounce|must not be empty/.test(err.message)) return [];
    throw err;
  }
  if (result.ids.length <= limit) return [result];
  const parts = text.split(/(?<=[,;:—])\s+/);
  if (parts.length > 1) return parts.flatMap((p) => phonemize(phonemizer, p, limit));
  const words = text.split(' ');
  const half = Math.ceil(words.length / 2);
  return [...phonemize(phonemizer, words.slice(0, half).join(' '), limit), ...phonemize(phonemizer, words.slice(half).join(' '), limit)];
}

/** Run the ONNX graph for one phonemized utterance. */
export async function synthesize(ort, session, { ids, stress }, { voice = 0, speed = 1.0, pitchShift = 0, pitchRange = 1 } = {}) {
  const n = ids.length;
  const f32 = (v) => new ort.Tensor('float32', new Float32Array([v]), [1]);
  const feeds = {
    tokens: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, n]),
    stress: new ort.Tensor('int64', BigInt64Array.from(stress, BigInt), [1, n]),
    voice: new ort.Tensor('int64', BigInt64Array.from([BigInt(voice)]), [1]),
    speed: f32(speed),
    pitch_shift: f32(pitchShift),
    pitch_range: f32(pitchRange),
  };
  const out = await session.run(feeds);
  return out.audio.data; // Float32Array, 24 kHz mono
}
