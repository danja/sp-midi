// Stochastic Parrot for MIDI in the browser. The models run in worker.js; this
// file keeps a buffer of generated notes a few bars ahead of playback for each
// part (drums, melody, piano), schedules them on the Web Audio clock, and sends them
// to the built-in sounds and/or a MIDI port.
import { AudioOutput } from "./audio.js";
import { DrumKit, LANES, laneOf } from "./drums.js";
import { SOUNDS, Synth } from "./synth.js";

const TPQ = 96; // ticks per quarter note, as in the model's events
const BAR = TPQ * 4;
const AHEAD = BAR * 3; // keep this much generated ahead of the playhead
const CHUNK = 96; // tokens per request
const LOOKAHEAD_S = 0.12; // how far ahead notes are handed to Web Audio

const $ = (id) => document.getElementById(id);
const ui = {
  play: $("play"),
  parts: $("parts"),
  model: $("model"),
  tempo: $("tempo"),
  temperature: $("temperature"),
  density: $("density"),
  repetition: $("repetition"),
  topK: $("topk"),
  topP: $("topp"),
  seed: $("seed"),
  newSeed: $("new-seed"),
  sounds: $("sounds"),
  sound: $("sound"),
  midiEnable: $("midi-enable"),
  midiOut: $("midi-out"),
  download: $("download"),
  status: $("status"),
  speed: $("speed"),
  audio: $("audio"),
  canvas: $("roll"),
};

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let output = null;
let ctx = null;
let kit = null;
let synth = null;
let piano = null;
let midiAccess = null;

let playing = false;
let started = false; // every part's first chunk arrived and the clock is anchored
let anchorTime = 0;
let anchorTick = 0;

// One generated part. Each has its own model, buffer and place on the timeline.
class Part {
  constructor(name, { model, channel, play, silence }) {
    this.name = name;
    this.model = model; // () => name of the model to use
    this.channel = channel; // MIDI channel input
    this.play = play; // (event, time) on the built-in sounds
    this.silence = silence;
    this.epoch = 0; // bumped on every reset; stale worker replies are dropped
    this.pending = false;
    this.loadedModel = null;
    this.label = "";
    this.speed = "";
    this.offset = 0; // added to the worker's ticks
    this.generatedThrough = 0;
    this.buffered = false; // got a chunk since the last restart
    this.queue = []; // generated, not yet scheduled
    this.history = []; // scheduled, for the display and the MIDI download
    this.held = new Map(); // pitch -> tick it was struck
  }

  send(message) {
    worker.postMessage({ ...message, part: this.name, id: this.epoch });
  }

  get midiChannel() {
    return Math.min(16, Math.max(1, Number(this.channel.value) || 1)) - 1;
  }

  // Load the selected model (or just reseed it) and start a fresh timeline at
  // `from`, dropping anything generated but not yet scheduled.
  restartAt(from) {
    this.cancel();
    this.offset = from;
    this.generatedThrough = from;
    this.buffered = false;
    const seed = Number(ui.seed.value) >>> 0;
    if (this.model() !== this.loadedModel) {
      this.loadedModel = this.model();
      setStatus("loading model...");
      this.send({ type: "load", model: this.loadedModel, seed });
    } else {
      this.send({ type: "reset", seed });
    }
  }

  cancel() {
    this.epoch += 1;
    this.pending = false;
    this.queue = [];
  }

  request() {
    this.pending = true;
    this.send({ type: "generate", count: CHUNK, params: params() });
  }

  receive(data) {
    this.pending = false;
    this.buffered = true;
    const e = data.events;
    for (let i = 0; i < e.length; i += 4) {
      if (e[i + 1] === 1) this.releaseKey(e[i + 2], e[i] + this.offset);
      this.queue.push({ tick: e[i] + this.offset, on: e[i + 1] === 1, pitch: e[i + 2], velocity: e[i + 3] });
    }
    this.queue.sort((a, b) => a.tick - b.tick || a.on - b.on);
    const before = this.generatedThrough;
    this.generatedThrough = data.tick + this.offset;
    const ticks = this.generatedThrough - before;
    if (ticks > 0) {
      // How long a bar takes to generate against how long it plays.
      const factor = (ticks * secPerTick() * 1000) / data.ms;
      this.speed = `${this.name} ${(data.count / (data.ms / 1000)).toFixed(0)} tokens/s, ${factor.toFixed(1)}x real time`;
    }
  }

  // A key struck again while its last note is held ends that note, or the old
  // note's end would cut the new one short. The plugin does the same.
  releaseKey(pitch, tick) {
    for (const event of this.queue) {
      if (!event.on && event.pitch === pitch && event.tick > tick) event.tick = tick;
    }
  }

  schedule(now) {
    while (this.queue.length && timeOf(this.queue[0].tick) < now + LOOKAHEAD_S) {
      const event = this.queue.shift();
      const t = Math.max(timeOf(event.tick), now);
      if (ui.sounds.checked || !event.on) this.play(event, t);
      const channel = this.midiChannel;
      if (event.on) {
        sendMidi([0x90 | channel, event.pitch, event.velocity], t);
        this.held.set(event.pitch, event.tick);
      } else {
        sendMidi([0x80 | channel, event.pitch, 0], t);
        this.held.delete(event.pitch);
      }
      this.history.push(event);
    }
  }

  // Stop what is sounding. Notes cut off here get their end in the history
  // too, so the downloaded file has no hanging notes. A note can have been handed
  // over up to LOOKAHEAD_S before it starts, and then ends just after its start.
  notesOff() {
    const now = started ? Math.max(0, Math.round(tickAt(ctx.currentTime))) : 0;
    for (const [pitch, struck] of this.held) {
      const tick = Math.max(now, struck + 1);
      sendMidi([0x80 | this.midiChannel, pitch, 0], timeOf(tick));
      this.history.push({ tick, on: false, pitch, velocity: 0 });
    }
    this.held = new Map();
    this.silence();
  }
}

const parts = {
  drums: new Part("drums", {
    model: () => ui.model.value,
    channel: $("midi-channel"),
    play: (event, t) => event.on && kit.play(event.pitch, event.velocity, t),
    silence: () => {},
  }),
  melody: new Part("melody", {
    model: () => `melodic-${ui.model.value}`,
    channel: $("melody-channel"),
    play: (event, t) =>
      event.on ? synth.noteOn(event.pitch, event.velocity, t) : synth.noteOff(event.pitch, t),
    silence: () => synth && synth.allOff(ctx.currentTime),
  }),
  piano: new Part("piano", {
    model: () => `piano-${ui.model.value}`,
    channel: $("melody-channel"),
    play: (event, t) =>
      event.on ? piano.noteOn(event.pitch, event.velocity, t) : piano.noteOff(event.pitch, t),
    silence: () => piano && piano.allOff(ctx.currentTime),
  }),
};

// What suits piano: the recordings' own speed, and no repetition penalty, which
// pushes it out of key (docs/piano.md). The sliders go back to what they were
// when another part is picked.
const PIANO_SETTINGS = [[ui.tempo, 120], [ui.repetition, 1]];
let beforePiano = null;

function applyPianoSettings() {
  const on = active().includes(parts.piano);
  if (on === (beforePiano !== null)) return;
  const values = on ? PIANO_SETTINGS.map(([, value]) => value) : beforePiano;
  beforePiano = on ? PIANO_SETTINGS.map(([input]) => input.value) : null;
  PIANO_SETTINGS.forEach(([input], i) => {
    input.value = values[i];
    input.dispatchEvent(new Event("input"));
  });
}

// The parts that are switched on.
function active() {
  return ui.parts.value.split(" ").map((name) => parts[name]);
}

function labels() {
  return active().map((part) => part.label && `${part.name}: ${part.label}`).filter(Boolean).join("; ");
}

function secPerTick() {
  return 60 / (Number(ui.tempo.value) * TPQ);
}

function tickAt(time) {
  return anchorTick + (time - anchorTime) / secPerTick();
}

function timeOf(tick) {
  return anchorTime + (tick - anchorTick) * secPerTick();
}

function params() {
  return {
    temperature: Number(ui.temperature.value),
    density: Number(ui.density.value),
    repetitionPenalty: Number(ui.repetition.value),
    topK: Number(ui.topK.value),
    topP: Number(ui.topP.value),
  };
}

function setStatus(text) {
  ui.status.textContent = text;
}

worker.onmessage = ({ data }) => {
  const part = parts[data.part];
  if (data.type === "loaded") {
    part.label = data.label;
    setStatus(playing ? (started ? `playing ${labels()}` : "generating...") : `ready. ${labels()}`);
    return;
  }
  if (data.type === "error") {
    part.pending = false;
    setStatus(`error: ${data.message}`);
    return;
  }
  if (data.id !== part.epoch || data.type !== "events") return;
  part.receive(data);
  ui.speed.textContent = active().map((p) => p.speed).filter(Boolean).join("; ");
};

function midiPort() {
  if (!midiAccess || !ui.midiOut.value) return null;
  return midiAccess.outputs.get(ui.midiOut.value) || null;
}

function sendMidi(bytes, time) {
  const port = midiPort();
  if (!port) return;
  const at = performance.now() + Math.max(0, time - ctx.currentTime) * 1000;
  port.send(bytes, at);
}

function schedule() {
  if (!playing) return;
  const now = ctx.currentTime;
  if (!started && active().every((part) => part.buffered)) {
    started = true;
    anchorTick = 0;
    anchorTime = now + 0.1;
    setStatus(`playing ${labels()}`);
  }
  const playhead = started ? tickAt(now) : 0;
  for (const part of active()) {
    if (started) part.schedule(now);
    if (!part.pending && part.generatedThrough < playhead + AHEAD) part.request();
  }
}

async function start() {
  if (!ctx) {
    output = new AudioOutput();
    ctx = output.ctx;
    kit = new DrumKit(ctx, output.input);
    synth = new Synth(ctx, output.input);
    synth.sound = ui.sound.value;
    piano = new Synth(ctx, output.input, "piano");
  }
  if (!(await output.unlock())) {
    setStatus("the browser hasn't let audio start. Tap Play again.");
    return;
  }
  playing = true;
  started = false;
  for (const part of Object.values(parts)) part.history = [];
  ui.play.textContent = "Stop";
  setStatus("generating...");
  for (const part of active()) part.restartAt(0);
}

function stop() {
  for (const part of Object.values(parts)) {
    part.notesOff();
    part.cancel();
  }
  playing = false;
  started = false;
  output.release();
  ui.play.textContent = "Play";
  setStatus(`stopped. ${labels()}`);
}

// Parts, model or seed changed while playing: the `changed` parts carry on
// from the next bar, and parts switched off stop now.
function changeAtNextBar(changed) {
  const on = active();
  ui.sound.disabled = !on.includes(parts.melody);
  if (!playing) {
    // Fetch a newly picked model now, so Play starts quickly.
    for (const part of changed) if (on.includes(part)) part.restartAt(0);
    return;
  }
  for (const part of Object.values(parts)) {
    if (on.includes(part) && !changed.includes(part)) continue;
    part.notesOff();
    part.cancel();
  }
  const from = started ? Math.ceil((tickAt(ctx.currentTime) + TPQ) / BAR) * BAR : 0;
  for (const part of changed) if (on.includes(part)) part.restartAt(from);
  if (started) setStatus(`playing ${labels()}`);
}

// Keep the playhead where it is when the tempo changes.
function retime(oldSecPerTick) {
  if (!playing || !started) return;
  const now = ctx.currentTime;
  anchorTick = anchorTick + (now - anchorTime) / oldSecPerTick;
  anchorTime = now;
}

let lastSecPerTick = secPerTick();
ui.tempo.addEventListener("input", () => {
  retime(lastSecPerTick);
  lastSecPerTick = secPerTick();
  showValues();
});
ui.play.addEventListener("click", () => (playing ? stop() : start()));
let wasActive = active();
ui.parts.addEventListener("change", () => {
  const added = active().filter((part) => !wasActive.includes(part));
  wasActive = active();
  applyPianoSettings();
  changeAtNextBar(added);
});
ui.model.addEventListener("change", () => changeAtNextBar(active()));
ui.seed.addEventListener("change", () => changeAtNextBar(active()));
ui.sound.addEventListener("change", () => {
  if (synth) synth.sound = ui.sound.value;
});
ui.newSeed.addEventListener("click", () => {
  ui.seed.value = Math.floor(Math.random() * 10000);
  changeAtNextBar(active());
});

function showValues() {
  for (const input of document.querySelectorAll("input[type=range]")) {
    const out = document.querySelector(`output[for=${input.id}]`);
    if (out) out.textContent = input.value;
  }
}
for (const input of document.querySelectorAll("input[type=range]")) {
  input.addEventListener("input", showValues);
}
showValues();

ui.midiEnable.addEventListener("click", async () => {
  if (!navigator.requestMIDIAccess) {
    setStatus("this browser has no Web MIDI");
    return;
  }
  try {
    midiAccess = await navigator.requestMIDIAccess();
  } catch (error) {
    setStatus(`MIDI access refused: ${error.message || error}`);
    return;
  }
  const fill = () => {
    const current = ui.midiOut.value;
    ui.midiOut.innerHTML = '<option value="">none</option>';
    for (const port of midiAccess.outputs.values()) {
      const option = document.createElement("option");
      option.value = port.id;
      option.textContent = port.name;
      ui.midiOut.append(option);
    }
    ui.midiOut.value = current;
  };
  fill();
  midiAccess.onstatechange = fill;
  ui.midiOut.disabled = false;
  ui.midiEnable.disabled = true;
});

// A format 0 Standard MIDI File of everything played since Play. Events carry
// their channel; `programs` is a list of [channel, program].
function midiFile(events, bpm, programs) {
  const bytes = [];
  const vlq = (n) => {
    const out = [n & 0x7f];
    while ((n >>= 7)) out.unshift((n & 0x7f) | 0x80);
    bytes.push(...out);
  };
  const usPerQuarter = Math.round(60000000 / bpm);
  vlq(0);
  bytes.push(0xff, 0x51, 0x03, (usPerQuarter >> 16) & 0xff, (usPerQuarter >> 8) & 0xff, usPerQuarter & 0xff);
  for (const [channel, program] of programs) {
    vlq(0);
    bytes.push(0xc0 | channel, program);
  }
  let last = 0;
  for (const e of events) {
    vlq(Math.max(0, Math.round(e.tick - last)));
    last = Math.max(last, e.tick);
    bytes.push((e.on ? 0x90 : 0x80) | e.channel, e.pitch, e.on ? e.velocity : 0);
  }
  vlq(0);
  bytes.push(0xff, 0x2f, 0x00);
  const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, (TPQ >> 8) & 0xff, TPQ & 0xff];
  const len = bytes.length;
  const track = [0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 0xff, (len >> 16) & 0xff, (len >> 8) & 0xff, len & 0xff];
  return new Uint8Array([...header, ...track, ...bytes]);
}

ui.download.addEventListener("click", () => {
  const onChannel = (part, channel) => part.history.map((e) => ({ ...e, channel }));
  const events = [...onChannel(parts.drums, 9), ...onChannel(parts.melody, 0), ...onChannel(parts.piano, 0)];
  if (!events.length) {
    setStatus("nothing played yet");
    return;
  }
  events.sort((a, b) => a.tick - b.tick || a.on - b.on);
  const programs = [];
  if (parts.melody.history.length) programs.push([0, SOUNDS[ui.sound.value].program]);
  else if (parts.piano.history.length) programs.push([0, SOUNDS.piano.program]);
  const data = midiFile(events, Number(ui.tempo.value), programs);
  const url = URL.createObjectURL(new Blob([data], { type: "audio/midi" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `stochastic-parrot-${ui.parts.value.replace(" ", "-")}-${ui.seed.value}.mid`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

// One row per drum group in `area`, with a mark for each hit.
function drawDrums(g, part, area, view) {
  const laneH = area.height / LANES.length;
  LANES.forEach((lane, i) => {
    g.fillStyle = i % 2 ? "#1c2230" : "#191e2b";
    g.fillRect(0, area.top + i * laneH, area.width, laneH);
    g.fillStyle = "#8b95a8";
    g.fillText(lane, 8, area.top + i * laneH + laneH / 2);
  });
  drawGrid(g, area, view);
  const hits = (events, alpha) => {
    for (const e of events) {
      if (!e.on || e.tick < view.from || e.tick > view.to) continue;
      const lane = LANES.indexOf(laneOf(e.pitch));
      g.globalAlpha = alpha * (0.35 + (0.65 * e.velocity) / 127);
      g.fillStyle = "#4fd1c5";
      g.fillRect(view.x(e.tick) - 2, area.top + lane * laneH + laneH * 0.15, 5, laneH * 0.7);
    }
    g.globalAlpha = 1;
  };
  hits(part.history.slice(-400), 1);
  hits(part.queue, 0.45);
}

// A piano roll in `area`, scaled to the pitches in view.
function drawMelody(g, part, area, view) {
  const played = part.history.slice(-400);
  const open = new Map();
  const notes = [];
  for (const e of [...played, ...part.queue]) {
    const before = open.get(e.pitch);
    if (before) {
      before.end = e.tick;
      open.delete(e.pitch);
    }
    if (!e.on) continue;
    const note = { start: e.tick, end: view.to, pitch: e.pitch, velocity: e.velocity };
    open.set(e.pitch, note);
    notes.push(note);
  }
  const visible = notes.filter((n) => n.end >= view.from && n.start <= view.to);
  let low = Math.min(...visible.map((n) => n.pitch), 127) - 2;
  let high = Math.max(...visible.map((n) => n.pitch), 0) + 2;
  if (!visible.length) [low, high] = [48, 72];
  low = Math.min(low, high - 16);
  const rowH = area.height / (high - low + 1);
  const y = (pitch) => area.top + (high - pitch) * rowH;

  g.fillStyle = "#191e2b";
  g.fillRect(0, area.top, area.width, area.height);
  for (let pitch = low; pitch <= high; pitch++) {
    if (pitch % 12 !== 0) continue;
    g.fillStyle = "#1f2636";
    g.fillRect(0, y(pitch), area.width, rowH);
    g.fillStyle = "#8b95a8";
    g.fillText(`C${pitch / 12 - 1}`, 8, y(pitch) + rowH / 2);
  }
  drawGrid(g, area, view);
  for (const n of visible) {
    const from = Math.max(view.x(n.start), view.left);
    const to = Math.min(view.x(n.end), area.width);
    const alpha = n.start > view.playhead ? 0.45 : 1;
    g.globalAlpha = alpha * (0.35 + (0.65 * n.velocity) / 127);
    g.fillStyle = "#b794f4";
    g.fillRect(from, y(n.pitch), Math.max(3, to - from - 1), Math.max(2, rowH - 1));
  }
  g.globalAlpha = 1;
}

function drawGrid(g, area, view) {
  for (let t = Math.ceil(view.from / TPQ) * TPQ; t < view.to; t += TPQ) {
    g.fillStyle = t % BAR === 0 ? "#3a4459" : "#262d3c";
    g.fillRect(view.x(t), area.top, 1, area.height);
  }
}

// From one bar behind the playhead to three bars ahead.
function draw() {
  const canvas = ui.canvas;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "12px system-ui, sans-serif";
  g.textBaseline = "middle";
  const left = 64;
  const playhead = playing && started ? tickAt(ctx.currentTime) : 0;
  const from = playhead - BAR;
  const to = from + BAR * 4;
  const x = (tick) => left + ((tick - from) / (to - from)) * (w - left);
  const view = { from, to, x, left, playhead };

  const on = active();
  const gap = 6;
  const height = (h - gap * (on.length - 1)) / on.length;
  on.forEach((part, i) => {
    const area = { top: i * (height + gap), height, width: w };
    (part === parts.drums ? drawDrums : drawMelody)(g, part, area, view);
  });
  g.fillStyle = "#f6ad55";
  g.fillRect(x(playhead), 0, 2, h);
  requestAnimationFrame(draw);
}

setInterval(schedule, 25);
setInterval(() => {
  if (playing) ui.audio.textContent = output.describe();
}, 250);
requestAnimationFrame(draw);

// Load the models straight away so Play starts quickly. A reloaded page can
// come back with Piano picked.
applyPianoSettings();
changeAtNextBar(active());
