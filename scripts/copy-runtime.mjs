// Copies the WebAssembly runtimes into public/runtime so the app never depends on a CDN
// and keeps working offline after the first visit.
import { cpSync, mkdirSync } from 'node:fs';

const jobs = [
  ['node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', 'public/runtime/ort/ort-wasm-simd-threaded.mjs'],
  ['node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', 'public/runtime/ort/ort-wasm-simd-threaded.wasm'],
  ['node_modules/@wllama/wllama/esm/wasm/wllama.wasm', 'public/runtime/wllama/wllama.wasm'],
];

for (const [from, to] of jobs) {
  mkdirSync(to.slice(0, to.lastIndexOf('/')), { recursive: true });
  cpSync(from, to);
}
console.log(`copied ${jobs.length} runtime files into public/runtime`);
