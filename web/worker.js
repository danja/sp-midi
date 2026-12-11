// Runs the model off the main thread. The femtoGPT transformer takes tens of
// milliseconds a token in wasm, which would stall the page and the audio
// scheduler if it ran there.
import init, { Generator } from "./pkg/sp_midi_wasm.js";

const generators = {}; // one per part: "drums", "melody"
const ready = init();

function reply(message, transfer = []) {
  self.postMessage(message, transfer);
}

self.onmessage = async ({ data }) => {
  try {
    await ready;
    switch (data.type) {
      case "load": {
        if (generators[data.part]) generators[data.part].free();
        delete generators[data.part];
        const generator = new Generator(data.model, data.seed);
        generators[data.part] = generator;
        reply({ type: "loaded", part: data.part, id: data.id, label: generator.label() });
        break;
      }
      case "reset": {
        generators[data.part].reset(data.seed);
        reply({ type: "reset", part: data.part, id: data.id });
        break;
      }
      case "generate": {
        const started = performance.now();
        const p = data.params;
        const generator = generators[data.part];
        const events = generator.generate(
          data.count,
          p.temperature,
          p.topK,
          p.topP,
          p.repetitionPenalty,
          p.density,
        );
        const ms = performance.now() - started;
        reply(
          { type: "events", part: data.part, id: data.id, events, tick: generator.tick(), ms, count: data.count },
          [events.buffer],
        );
        break;
      }
    }
  } catch (error) {
    reply({ type: "error", part: data.part, id: data.id, message: String(error && error.message ? error.message : error) });
  }
};
