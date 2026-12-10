// AudioWorklet on the browser's real-time audio thread.
// Runs at the device's native rate (Firefox and Safari refuse mismatched rates),
// downsamples to 16 kHz with a box filter (cheap anti-aliasing), and hands fixed
// 512-sample frames (32 ms) to the ears worker by transfer, with no copy.
const OUT_RATE = 16000;
const FRAME = 512;

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / OUT_RATE; // input samples per output sample
    this.acc = 0;     // running sum for the current output sample
    this.accN = 0;    // how many inputs are in it
    this.phase = 0;   // fractional input position within the current output sample
    this.frame = new Float32Array(FRAME);
    this.fill = 0;
    this.port.onmessage = (e) => {
      if (e.data?.type === 'connect') this.out = e.data.port;
    };
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || !this.out) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i];
      this.accN++;
      this.phase += 1;
      if (this.phase >= this.step) {
        this.phase -= this.step;
        this.frame[this.fill++] = this.acc / this.accN;
        this.acc = 0;
        this.accN = 0;
        if (this.fill === FRAME) {
          const done = this.frame;
          this.out.postMessage(done, [done.buffer]);
          this.frame = new Float32Array(FRAME);
          this.fill = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('mic-processor', MicProcessor);
