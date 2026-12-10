// AudioWorklet on the browser's real-time audio thread.
// Runs at the device's native rate (Firefox and Safari refuse mismatched rates) and downsamples
// to 16 kHz the way a DSP front end would: a windowed-sinc low-pass FIR (cut-off 7 kHz,
// Blackman window, 96 taps, about -70 dB above 8.4 kHz) evaluated only at the output instants.
// A plain average of neighbouring samples lets 8-16 kHz hiss fold back onto speech, which
// smears consonants ("s", "t", "f") that recognisers depend on.
// Output: fixed 512-sample frames (32 ms) handed to the ears worker by transfer, with no copy.
const OUT_RATE = 16000;
const FRAME = 512;
const TAPS = 96;
const CUTOFF_HZ = 7000;

function designLowPass(rate) {
  const h = new Float32Array(TAPS);
  const fc = CUTOFF_HZ / rate; // cycles per sample
  const m = TAPS - 1;
  let sum = 0;
  for (let n = 0; n < TAPS; n++) {
    const x = n - m / 2;
    const sinc = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
    const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * n) / m) + 0.08 * Math.cos((4 * Math.PI * n) / m);
    h[n] = sinc * w;
    sum += h[n];
  }
  for (let n = 0; n < TAPS; n++) h[n] /= sum; // unity gain at DC
  return h;
}

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / OUT_RATE; // input samples per output sample
    this.h = designLowPass(sampleRate);
    this.hist = new Float32Array(TAPS * 2); // doubled ring: a contiguous window always exists
    this.pos = 0;
    this.phase = 0;
    this.frame = new Float32Array(FRAME);
    this.fill = 0;
    this.port.onmessage = (e) => {
      if (e.data?.type === 'connect') this.out = e.data.port;
    };
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || !this.out) return true;
    const { h, hist } = this;
    for (let i = 0; i < ch.length; i++) {
      // Write each sample twice so hist[pos .. pos+TAPS) is always the latest TAPS samples.
      hist[this.pos] = ch[i];
      hist[this.pos + TAPS] = ch[i];
      this.pos = (this.pos + 1) % TAPS;
      this.phase += 1;
      if (this.phase >= this.step) {
        this.phase -= this.step;
        let acc = 0;
        const base = this.pos; // oldest sample in the window
        for (let k = 0; k < TAPS; k++) acc += h[k] * hist[base + k];
        this.frame[this.fill++] = acc;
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
