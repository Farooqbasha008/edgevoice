// Gapless playback queue. Clauses arrive one at a time and are scheduled back to back
// on the audio clock. stop() cuts everything instantly (barge-in).
export class Player {
  constructor(ctx) {
    this.ctx = ctx;
    this.gain = ctx.createGain();
    this.gain.connect(ctx.destination);
    this.sources = new Set();
    this.endsAt = 0;
    this.onIdle = null;
    this.onFirstAudio = null;
    this._idleTimer = null;
    this._firstSent = false;
  }

  get playing() { return this.ctx.currentTime < this.endsAt - 0.01; }

  // Seconds of audio still queued; the scheduler uses this as the TTS deadline.
  get bufferedSec() { return Math.max(0, this.endsAt - this.ctx.currentTime); }

  beginTurn() { this._firstSent = false; }

  enqueue(pcm, sampleRate) {
    const buf = this.ctx.createBuffer(1, pcm.length, sampleRate);
    buf.copyToChannel(pcm, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.gain);
    // Underrun: the previous clause already finished before this one arrived (an audible gap).
    if (this._firstSent && this.endsAt > 0 && this.ctx.currentTime > this.endsAt) {
      this.onGap?.((this.ctx.currentTime - this.endsAt) * 1000);
    }
    const startAt = Math.max(this.ctx.currentTime + 0.02, this.endsAt);
    src.start(startAt);
    this.endsAt = startAt + buf.duration;
    this.sources.add(src);
    src.onended = () => { this.sources.delete(src); this._checkIdle(); };
    if (!this._firstSent) {
      this._firstSent = true;
      const delayMs = (startAt - this.ctx.currentTime) * 1000;
      this.onFirstAudio?.(performance.now() + delayMs);
    }
    clearTimeout(this._idleTimer);
  }

  stop() {
    for (const s of this.sources) { try { s.stop(); } catch { /* already stopped */ } }
    this.sources.clear();
    this.endsAt = 0;
    this._checkIdle();
  }

  _checkIdle() {
    if (this.sources.size === 0) {
      clearTimeout(this._idleTimer);
      this._idleTimer = setTimeout(() => { if (this.sources.size === 0) this.onIdle?.(); }, 30);
    }
  }
}
