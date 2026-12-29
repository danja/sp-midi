// Runs the model off the main thread. The femtoGPT transformer takes tens of
// milliseconds a token in wasm, which would stall the page and the audio
// scheduler if it ran there.
import init, { Generator } from "./pkg/sp_midi_wasm.js";

const generators = {}; // one per part: "drums", "melody", "piano"
const ready = init();
const files = new Map(); // model name -> promise of [weights, config]

// The models live in models/ next to the page, fetched when first used so the
// page doesn't download all six (the transformers are 4.8 MB each).
function fetchModel(name) {
  if (!files.has(name)) {
    const get = async (suffix, as) => {
      const response = await fetch(new URL(`./models/${name}.${suffix}`, import.meta.url));
      if (!response.ok) throw new Error(`could not fetch model ${name}: ${response.status}`);
      return as === "text" ? response.text() : new Uint8Array(await response.arrayBuffer());
    };
    const loading = Promise.all([get("safetensors"), get("json", "text")]);
    loading.catch(() => files.delete(name));
    files.set(name, loading);
  }
  return files.get(name);
}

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
        const [weights, config] = await fetchModel(data.model);
        const generator = Generator.fromBytes(weights, config, data.seed);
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
