import { defineConfig } from 'vite';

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
  // Build id in every telemetry event, so logs can be matched to the exact deployed commit.
  define: { __BUILD__: JSON.stringify((process.env.VERCEL_GIT_COMMIT_SHA || 'local').slice(0, 7)) },
  server: { headers: isolation },
  preview: { headers: isolation },
  optimizeDeps: {
    // These packages manage their own workers and WebAssembly files.
    exclude: ['@wllama/wllama', '@huggingface/transformers', 'onnxruntime-web'],
  },
  worker: { format: 'es' },
  build: { target: 'es2022' },
});
