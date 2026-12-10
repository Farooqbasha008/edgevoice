import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

// Cross-origin isolation unlocks SharedArrayBuffer, which multi-threaded WebAssembly needs.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

// The libraries reference GPU/asyncify builds of ONNX Runtime (~55 MB) that we never load:
// both workers point wasmPaths at the plain CPU build in public/runtime. Drop them from the deploy.
const dropUnusedOrt = {
  name: 'drop-unused-ort-builds',
  generateBundle(_, bundle) {
    for (const name of Object.keys(bundle)) {
      if (/ort-wasm-simd-threaded\.(asyncify|jsep|jspi)[^/]*\.wasm$/.test(name)) delete bundle[name];
    }
  },
};

export default defineConfig({
  plugins: [dropUnusedOrt],
  server: { headers: isolation },
  preview: { headers: isolation },
  resolve: {
    alias: {
      // kitten-tts-js tries the Node runtime first; in the browser that import must fail fast.
      'onnxruntime-node': fileURLToPath(new URL('./src/shims/no-node-runtime.js', import.meta.url)),
    },
  },
  optimizeDeps: {
    // These packages manage their own workers and WebAssembly files.
    exclude: ['@wllama/wllama', '@huggingface/transformers', 'onnxruntime-web'],
  },
  worker: { format: 'es' },
  build: { target: 'es2022' },
});
