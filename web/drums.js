// A small synthesized drum kit for General MIDI drum notes, so the page
// makes sound without samples or a MIDI device.

export const LANES = ["kick", "snare", "hats", "toms", "cymbals", "other"];

export function laneOf(pitch) {
  if (pitch === 35 || pitch === 36) return "kick";
  if (pitch === 37 || pitch === 38 || pitch === 39 || pitch === 40) return "snare";
  if (pitch === 42 || pitch === 44 || pitch === 46 || pitch === 54) return "hats";
  if ([41, 43, 45, 47, 48, 50].includes(pitch)) return "toms";
  if ([49, 51, 52, 53, 55, 57, 59].includes(pitch)) return "cymbals";
  return "other";
}

export class DrumKit {
  constructor(ctx) {
    this.ctx = ctx;
    this.out = ctx.createGain();
    this.out.gain.value = 0.8;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -14;
    comp.ratio.value = 4;
    this.out.connect(comp).connect(ctx.destination);
    const length = ctx.sampleRate * 2;
    this.noise = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = this.noise.getChannelData(0);
    for (let i = 0; i < length; i++) data[i] = Math.random() * 2 - 1;
  }

  envelope(t, peak, decay) {
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(Math.max(peak, 0.0002), t + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    g.connect(this.out);
    return g;
  }

  noiseBurst(t, peak, decay, type, freq, q = 0.7) {
    const src = this.ctx.createBufferSource();
    src.buffer = this.noise;
    const filter = this.ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = freq;
    filter.Q.value = q;
    src.connect(filter).connect(this.envelope(t, peak, decay));
    src.start(t, Math.random() * 1.5);
    src.stop(t + decay + 0.05);
  }

  tone(t, peak, decay, type, from, to) {
    const osc = this.ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(from, t);
    if (to !== from) osc.frequency.exponentialRampToValueAtTime(to, t + decay * 0.6);
    osc.connect(this.envelope(t, peak, decay));
    osc.start(t);
    osc.stop(t + decay + 0.05);
  }

  play(pitch, velocity, t) {
    const v = Math.max(0.05, velocity / 127);
    switch (pitch) {
      case 35:
      case 36:
        this.tone(t, v, 0.4, "sine", 150, 42);
        this.noiseBurst(t, v * 0.15, 0.02, "lowpass", 3000);
        return;
      case 37:
        this.noiseBurst(t, v * 0.6, 0.04, "bandpass", 2500, 2);
        return;
      case 38:
      case 40:
        this.noiseBurst(t, v * 0.7, 0.2, "highpass", 1200);
        this.tone(t, v * 0.4, 0.1, "triangle", 220, 170);
        return;
      case 39:
        for (const d of [0, 0.012, 0.024]) this.noiseBurst(t + d, v * 0.5, d === 0.024 ? 0.15 : 0.02, "bandpass", 1500, 1.5);
        return;
      case 42:
      case 44:
        this.noiseBurst(t, v * 0.35, 0.05, "highpass", 7500);
        return;
      case 46:
        this.noiseBurst(t, v * 0.35, 0.35, "highpass", 7000);
        return;
      case 54:
        this.noiseBurst(t, v * 0.3, 0.12, "bandpass", 9000, 2);
        return;
      case 41:
      case 43:
      case 45:
      case 47:
      case 48:
      case 50: {
        const f = 70 + (pitch - 41) * 14;
        this.tone(t, v * 0.8, 0.35, "sine", f * 1.4, f);
        return;
      }
      case 49:
      case 52:
      case 55:
      case 57:
        this.noiseBurst(t, v * 0.4, 1.4, "highpass", 4500);
        return;
      case 51:
      case 59:
        this.noiseBurst(t, v * 0.25, 0.7, "bandpass", 6000, 1.2);
        this.tone(t, v * 0.05, 0.5, "triangle", 3200, 3200);
        return;
      case 53:
        this.tone(t, v * 0.2, 0.6, "triangle", 2300, 2300);
        return;
      case 56:
        this.tone(t, v * 0.25, 0.3, "square", 540, 540);
        this.tone(t, v * 0.2, 0.3, "square", 800, 800);
        return;
      default: {
        const f = 440 * Math.pow(2, (pitch - 69) / 12);
        this.tone(t, v * 0.3, 0.12, "sine", f, f);
      }
    }
  }
}
