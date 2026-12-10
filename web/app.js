// sp-midi in the browser. The model runs in worker.js; this file keeps a
// buffer of generated notes a few bars ahead of playback, schedules them on
// the Web Audio clock, and sends them to the built-in kit and/or a MIDI port.
import { DrumKit, LANES, laneOf } from "./drums.js";

const TPQ = 96; // ticks per quarter note, as in the model's events
const BAR = TPQ * 4;
const AHEAD = BAR * 3; // keep this much generated ahead of the playhead
const CHUNK = 96; // tokens per request
const LOOKAHEAD_S = 0.12; // how far ahead notes are handed to Web Audio

const $ = (id) => document.getElementById(id);
const ui = {
  play: $("play"),
  model: $("model"),
  tempo: $("tempo"),
  temperature: $("temperature"),
  density: $("density"),
  repetition: $("repetition"),
  topK: $("topk"),
  topP: $("topp"),
  seed: $("seed"),
  newSeed: $("new-seed"),
  kit: $("kit"),
  midiEnable: $("midi-enable"),
  midiOut: $("midi-out"),
  midiChannel: $("midi-channel"),
  download: $("download"),
  status: $("status"),
  speed: $("speed"),
  canvas: $("roll"),
};

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let ctx = null;
let kit = null;
let midiAccess = null;

let epoch = 0; // bumped on every reset; stale worker replies are dropped
let pending = false;
let loadedModel = null;
let label = "";

let playing = false;
let started = false; // first chunk arrived and the clock is anchored
let anchorTime = 0;
let anchorTick = 0;
let offset = 0; // added to the worker's ticks
let generatedThrough = 0;
let queue = []; // generated, not yet scheduled
let history = []; // scheduled, for the display and the MIDI download
let held = new Set();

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

function send(message) {
  worker.postMessage({ ...message, id: epoch });
}

// Load the selected model (or just reseed it) and start a fresh timeline at
// `from`, dropping anything generated but not yet scheduled.
function restartAt(from) {
  epoch += 1;
  pending = false;
  queue = [];
  offset = from;
  generatedThrough = from;
  const seed = Number(ui.seed.value) >>> 0;
  if (ui.model.value !== loadedModel) {
    loadedModel = ui.model.value;
    setStatus("loading model...");
    send({ type: "load", model: loadedModel, seed });
  } else {
    send({ type: "reset", seed });
  }
}

function request() {
  pending = true;
  send({ type: "generate", count: CHUNK, params: params() });
}

worker.onmessage = ({ data }) => {
  if (data.type === "loaded") {
    label = data.label;
    setStatus(playing ? (started ? `playing: ${label}` : "generating...") : `ready: ${label}`);
    return;
  }
  if (data.type === "error") {
    pending = false;
    setStatus(`error: ${data.message}`);
    return;
  }
  if (data.id !== epoch) return;
  switch (data.type) {
    case "events": {
      pending = false;
      const e = data.events;
      for (let i = 0; i < e.length; i += 4) {
        queue.push({ tick: e[i] + offset, on: e[i + 1] === 1, pitch: e[i + 2], velocity: e[i + 3] });
      }
      queue.sort((a, b) => a.tick - b.tick || a.on - b.on);
      const before = generatedThrough;
      generatedThrough = data.tick + offset;
      const ticks = generatedThrough - before;
      if (ticks > 0) {
        // How long a bar takes to generate against how long it plays.
        const factor = (ticks * secPerTick() * 1000) / data.ms;
        ui.speed.textContent = `${(data.count / (data.ms / 1000)).toFixed(0)} tokens/s, ${factor.toFixed(1)}x real time`;
      }
      if (playing && !started) {
        started = true;
        anchorTick = offset;
        anchorTime = ctx.currentTime + 0.1;
        setStatus(`playing: ${label}`);
      }
      break;
    }
  }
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

function allNotesOff() {
  const port = midiPort();
  const channel = Number(ui.midiChannel.value) - 1;
  if (port) for (const pitch of held) port.send([0x80 | channel, pitch, 0]);
  held = new Set();
}

function schedule() {
  if (!playing) return;
  const now = ctx.currentTime;
  if (started) {
    const channel = Number(ui.midiChannel.value) - 1;
    while (queue.length && timeOf(queue[0].tick) < now + LOOKAHEAD_S) {
      const event = queue.shift();
      const t = Math.max(timeOf(event.tick), now);
      if (event.on) {
        if (ui.kit.checked) kit.play(event.pitch, event.velocity, t);
        sendMidi([0x90 | channel, event.pitch, event.velocity], t);
        held.add(event.pitch);
      } else {
        sendMidi([0x80 | channel, event.pitch, 0], t);
        held.delete(event.pitch);
      }
      history.push(event);
    }
  }
  const playhead = started ? tickAt(now) : offset;
  if (!pending && generatedThrough < playhead + AHEAD) request();
}

async function start() {
  if (!ctx) {
    ctx = new AudioContext({ latencyHint: "interactive" });
    kit = new DrumKit(ctx);
  }
  await ctx.resume();
  playing = true;
  started = false;
  history = [];
  ui.play.textContent = "Stop";
  setStatus("generating...");
  restartAt(0);
}

function stop() {
  playing = false;
  started = false;
  epoch += 1;
  pending = false;
  queue = [];
  allNotesOff();
  ui.play.textContent = "Play";
  setStatus(label ? `stopped: ${label}` : "stopped");
}

// Model or seed changed while playing: carry on from the next bar.
function changeAtNextBar() {
  if (!playing || !started) {
    if (playing) restartAt(0);
    return;
  }
  allNotesOff();
  const from = Math.ceil((tickAt(ctx.currentTime) + TPQ) / BAR) * BAR;
  restartAt(from);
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
ui.model.addEventListener("change", changeAtNextBar);
ui.seed.addEventListener("change", changeAtNextBar);
ui.newSeed.addEventListener("click", () => {
  ui.seed.value = Math.floor(Math.random() * 10000);
  changeAtNextBar();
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

// A format 0 Standard MIDI File of everything played since Play.
function midiFile(events, bpm, channel) {
  const bytes = [];
  const vlq = (n) => {
    const out = [n & 0x7f];
    while ((n >>= 7)) out.unshift((n & 0x7f) | 0x80);
    bytes.push(...out);
  };
  const usPerQuarter = Math.round(60000000 / bpm);
  vlq(0);
  bytes.push(0xff, 0x51, 0x03, (usPerQuarter >> 16) & 0xff, (usPerQuarter >> 8) & 0xff, usPerQuarter & 0xff);
  let last = 0;
  for (const e of events) {
    vlq(Math.max(0, Math.round(e.tick - last)));
    last = Math.max(last, e.tick);
    bytes.push(e.on ? 0x90 | channel : 0x80 | channel, e.pitch, e.on ? e.velocity : 0);
  }
  vlq(0);
  bytes.push(0xff, 0x2f, 0x00);
  const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, (TPQ >> 8) & 0xff, TPQ & 0xff];
  const len = bytes.length;
  const track = [0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 0xff, (len >> 16) & 0xff, (len >> 8) & 0xff, len & 0xff];
  return new Uint8Array([...header, ...track, ...bytes]);
}

ui.download.addEventListener("click", () => {
  if (!history.length) {
    setStatus("nothing played yet");
    return;
  }
  const events = [...history].sort((a, b) => a.tick - b.tick || a.on - b.on);
  const data = midiFile(events, Number(ui.tempo.value), 9);
  const url = URL.createObjectURL(new Blob([data], { type: "audio/midi" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `sp-midi-${ui.model.value}-${ui.seed.value}.mid`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

// Lanes of hits from one bar behind the playhead to three bars ahead.
function draw() {
  const canvas = ui.canvas;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const left = 64;
  const laneH = h / LANES.length;
  const playhead = playing && started ? tickAt(ctx.currentTime) : offset;
  const from = playhead - BAR;
  const span = BAR * 4;
  const x = (tick) => left + ((tick - from) / span) * (w - left);

  g.font = "12px system-ui, sans-serif";
  g.textBaseline = "middle";
  LANES.forEach((lane, i) => {
    g.fillStyle = i % 2 ? "#1c2230" : "#191e2b";
    g.fillRect(0, i * laneH, w, laneH);
    g.fillStyle = "#8b95a8";
    g.fillText(lane, 8, i * laneH + laneH / 2);
  });
  for (let t = Math.floor(from / TPQ) * TPQ; t < from + span; t += TPQ) {
    if (t < from) continue;
    g.fillStyle = t % BAR === 0 ? "#3a4459" : "#262d3c";
    g.fillRect(x(t), 0, 1, h);
  }
  const drawHits = (events, alpha) => {
    for (const e of events) {
      if (!e.on || e.tick < from || e.tick > from + span) continue;
      const lane = LANES.indexOf(laneOf(e.pitch));
      g.globalAlpha = alpha * (0.35 + (0.65 * e.velocity) / 127);
      g.fillStyle = "#4fd1c5";
      g.fillRect(x(e.tick) - 2, lane * laneH + 6, 5, laneH - 12);
    }
    g.globalAlpha = 1;
  };
  drawHits(history.slice(-400), 1);
  drawHits(queue, 0.45);
  g.fillStyle = "#f6ad55";
  g.fillRect(x(playhead), 0, 2, h);
  requestAnimationFrame(draw);
}

setInterval(schedule, 25);
requestAnimationFrame(draw);

// Load the default model straight away so Play starts quickly.
loadedModel = ui.model.value;
send({ type: "load", model: loadedModel, seed: Number(ui.seed.value) >>> 0 });
setStatus("loading model...");
