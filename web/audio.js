// Getting sound out of browsers that are strict about it, phones above all,
// and saying so when there isn't any.

// Half a second of silence as a WAV file, for the iOS workaround below.
function silentWav() {
  const samples = 4000;
  const bytes = new DataView(new ArrayBuffer(44 + samples));
  const text = (at, s) => [...s].forEach((c, i) => bytes.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  bytes.setUint32(4, 36 + samples, true);
  text(8, "WAVEfmt ");
  bytes.setUint32(16, 16, true);
  bytes.setUint16(20, 1, true); // PCM
  bytes.setUint16(22, 1, true); // mono
  bytes.setUint32(24, 8000, true);
  bytes.setUint32(28, 8000, true);
  bytes.setUint16(32, 1, true);
  bytes.setUint16(34, 8, true); // 8 bits, where 128 is silence
  text(36, "data");
  bytes.setUint32(40, samples, true);
  for (let i = 0; i < samples; i++) bytes.setUint8(44 + i, 128);
  return URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
}

const isIOS =
  /iPhone|iPad|iPod/.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

export class AudioOutput {
  // Create it, and call `unlock`, inside a click handler: browsers only let
  // audio start from one.
  constructor() {
    const Context = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Context({ latencyHint: "interactive" });
    this.input = this.ctx.createGain();
    this.input.gain.value = 0.7; // drums and melody together stay below clipping
    this.meter = this.ctx.createAnalyser();
    this.meter.fftSize = 2048;
    this.input.connect(this.meter).connect(this.ctx.destination);
    this.samples = new Float32Array(this.meter.fftSize);
    this.peak = 0;
    // Coming back to the page, or after a phone call, audio can stay stopped.
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.wanted) this.ctx.resume().catch(() => {});
    });
  }

  // Everything here has to start before the first `await`, or it no longer
  // counts as part of the click. Resolves once audio runs, or after a second.
  async unlock() {
    this.wanted = true;
    // iOS plays Web Audio as a sound effect, which the silent switch mutes.
    // Asking for playback makes it behave like a music app; older versions need
    // a media element playing for the same result.
    if (navigator.audioSession) {
      navigator.audioSession.type = "playback";
    } else if (isIOS) {
      if (!this.silence) {
        this.silence = new Audio(silentWav());
        this.silence.loop = true;
      }
      this.silence.play().catch(() => {});
    }
    const blip = this.ctx.createBufferSource();
    blip.buffer = this.ctx.createBuffer(1, 1, this.ctx.sampleRate);
    blip.connect(this.input);
    blip.start();
    const resumed = this.ctx.resume().catch(() => {});
    await Promise.race([resumed, new Promise((resolve) => setTimeout(resolve, 1000))]);
    return this.running;
  }

  release() {
    this.wanted = false;
    if (this.silence) this.silence.pause();
  }

  get running() {
    return this.ctx.state === "running";
  }

  // What the page is sending to the device. If this shows a level and nothing
  // is heard, the sound is being lost after the browser: volume, mute, routing.
  describe() {
    if (!this.running) return `audio ${this.ctx.state}`;
    this.meter.getFloatTimeDomainData(this.samples);
    const now = this.samples.reduce((max, x) => Math.max(max, Math.abs(x)), 0);
    this.peak = Math.max(now, this.peak * 0.8);
    const level = this.peak > 0.001 ? `${(20 * Math.log10(this.peak)).toFixed(0)} dB` : "silent";
    return `audio running, level ${level}`;
  }
}
