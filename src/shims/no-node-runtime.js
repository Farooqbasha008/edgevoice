// Stand-in for onnxruntime-node in the browser build: importing it always fails,
// so libraries that try Node first fall back to onnxruntime-web.
throw new Error('onnxruntime-node is not available in the browser');
