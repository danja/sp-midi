// Runs the built wasm module (web/pkg) in Node with the models in web/models:
// all must load and play notes. Used by .github/workflows/web.yml after wasm-bindgen.
import { readFile } from "node:fs/promises";
import init, { Generator, modelNames, ticksPerQuarter } from "../web/pkg/sp_midi_wasm.js";

const wasm = await readFile(new URL("../web/pkg/sp_midi_wasm_bg.wasm", import.meta.url));
await init({ module_or_path: wasm });

for (const name of modelNames()) {
  const model = (suffix) => new URL(`../web/models/${name}.${suffix}`, import.meta.url);
  const weights = new Uint8Array(await readFile(model("safetensors")));
  const config = await readFile(model("json"), "utf8");
  const generator = Generator.fromBytes(weights, config, 1);
  const started = performance.now();
  let notes = 0;
  const chunks = 3;
  for (let i = 0; i < chunks; i++) {
    const events = generator.generate(96, 0.8, 40, 0.92, 1.0, 0.0);
    for (let j = 1; j < events.length; j += 4) notes += events[j];
  }
  const seconds = (performance.now() - started) / 1000;
  const bars = generator.tick() / (ticksPerQuarter() * 4);
  console.log(
    `${generator.label()}: ${notes} notes in ${bars.toFixed(1)} bars, ` +
      `${((chunks * 96) / seconds).toFixed(0)} tokens/s`,
  );
  if (notes === 0) throw new Error(`${name} played nothing`);
  generator.free();
}
