// A small polyphonic synth for melodic parts, so the page makes sound without
// samples or a MIDI device. Each sound is one or two oscillators, a low-pass
// filter that closes as the note goes on, and an envelope.

// `program` is the General MIDI program (from 0) written to downloaded files.
export const SOUNDS = {
  piano: { waves: [["triangle", 1, 0.8], ["sine", 2, 0.3], ["sine", 3, 0.12]], attack: 0.003, decay: 3.5, sustain: 0, release: 0.2, cutoff: 9, gain: 0.28, program: 0 },
  keys: { waves: [["sine", 1, 1], ["triangle", 2, 0.25]], attack: 0.004, decay: 0.9, sustain: 0.15, release: 0.15, cutoff: 8, gain: 0.3, program: 4 },
  bass: { waves: [["sawtooth", 1, 0.6], ["sine", 1, 0.8]], attack: 0.005, decay: 0.4, sustain: 0.5, release: 0.08, cutoff: 5, gain: 0.35, program: 33 },
  pluck: { waves: [["sawtooth", 1, 0.7], ["square", 1.003, 0.3]], attack: 0.002, decay: 0.25, sustain: 0.01, release: 0.1, cutoff: 10, gain: 0.25, program: 25 },
  pad: { waves: [["sawtooth", 0.997, 0.5], ["sawtooth", 1.003, 0.5]], attack: 0.12, decay: 0.5, sustain: 0.7, release: 0.5, cutoff: 4, gain: 0.16, program: 89 },
};

const MAX_NOTE_S = 12; // a note whose end never comes stops here

export class Synth {
  constructor(ctx, output, sound = "keys") {
    this.ctx = ctx;
    this.sound = sound;
    this.active = new Map(); // pitch -> sounding note
    this.out = ctx.createGain();
    this.out.gain.value = 0.8;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16;
    comp.ratio.value = 4;
    this.out.connect(comp).connect(output);
  }

  noteOn(pitch, velocity, t) {
    this.noteOff(pitch, t);
    const s = SOUNDS[this.sound];
    const f = 440 * Math.pow(2, (pitch - 69) / 12);
    const peak = s.gain * Math.max(0.08, velocity / 127);

    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0, t);
    env.gain.linearRampToValueAtTime(peak, t + s.attack);
    env.gain.setTargetAtTime(peak * s.sustain, t + s.attack, s.decay / 3);

    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    const open = Math.min(f * s.cutoff, 12000);
    filter.frequency.setValueAtTime(open, t);
    filter.frequency.setTargetAtTime(Math.max(open * 0.4, 200), t + s.attack, s.decay / 2);
    filter.connect(env).connect(this.out);

    const oscillators = s.waves.map(([type, ratio, level]) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.value = f * ratio;
      gain.gain.value = level;
      osc.connect(gain).connect(filter);
      osc.start(t);
      osc.stop(t + MAX_NOTE_S);
      return osc;
    });
    this.active.set(pitch, { env, oscillators, start: t, release: s.release });
  }

  noteOff(pitch, t) {
    const note = this.active.get(pitch);
    if (!note) return;
    this.active.delete(pitch);
    const end = Math.max(t, note.start + 0.03);
    note.env.gain.setTargetAtTime(0, end, note.release / 3);
    for (const osc of note.oscillators) osc.stop(end + note.release * 2);
  }

  allOff(t) {
    for (const pitch of [...this.active.keys()]) this.noteOff(pitch, t);
  }
}
