// AudioWorklet: microphone (context rate, usually 48 kHz) -> 16 kHz mono s16le in 20 ms packets
// (320 samples = 640 bytes) for /ws/speak. A one-pole low-pass at ~7 kHz limits aliasing before
// linear-interpolation resampling. Also posts the input RMS level about every 100 ms.
class MicTo16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.alpha = 1 - Math.exp(-2 * Math.PI * 7000 / sampleRate);
    this.y = 0; this.prev = 0; this.pos = 0;
    this.out = new Int16Array(320); this.n = 0;
    this.sq = 0; this.cnt = 0;
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input || !input.length) return true;
    const f = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) {
      this.y += this.alpha * (input[i] - this.y);
      f[i] = this.y;
      this.sq += input[i] * input[i];
    }
    this.cnt += input.length;
    let p = this.pos;
    while (p < f.length - 1) {
      const i = Math.floor(p), frac = p - i;
      const a = i < 0 ? this.prev : f[i], b = f[i + 1];
      const v = Math.max(-1, Math.min(1, a + (b - a) * frac));
      this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
      if (this.n === this.out.length) {
        this.port.postMessage({ pcm: this.out.buffer }, [this.out.buffer]);
        this.out = new Int16Array(320); this.n = 0;
      }
      p += this.step;
    }
    this.pos = p - f.length;
    this.prev = f[f.length - 1];
    if (this.cnt >= sampleRate / 10) {
      this.port.postMessage({ level: Math.sqrt(this.sq / this.cnt) });
      this.sq = 0; this.cnt = 0;
    }
    return true;
  }
}
registerProcessor('mic-to-16k', MicTo16k);
