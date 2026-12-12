//! sp-midi in the browser: the plugin's embedded models, sampler and decoder
//! behind a small wasm-bindgen API. `web/` is the page that uses it.
//!
//! `Generator::generate` returns events as a flat `Uint32Array`, four numbers
//! per event: tick (96 per quarter note), 1 for note on or 0 for note off,
//! MIDI pitch, and velocity 0-127 (0 for note off).

use rand::rngs::StdRng;
use rand::SeedableRng;
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::nn::embedded::EmbeddedModel;
use sp_midi::runtime::{MusicEvent, MusicEventKind, SamplingOptions};
use sp_midi::session::Voice;
use wasm_bindgen::prelude::*;

/// A checkpoint and its config from the plugin's assets.
macro_rules! asset {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!(
                "../../plugin/sp-midi-vst3/assets/",
                $name,
                ".safetensors"
            )) as &[u8],
            include_str!(concat!("../../plugin/sp-midi-vst3/assets/", $name, ".json")),
        )
    };
}

/// Name, weights and config. The first two play drums.
const MODELS: [(&str, &[u8], &str); 4] = [
    asset!("lstm"),
    asset!("transformer"),
    asset!("melodic-lstm"),
    asset!("melodic-transformer"),
];

fn js_error(error: anyhow::Error) -> JsError {
    JsError::new(&format!("{error:#}"))
}

/// Ticks per quarter note in generated events.
#[wasm_bindgen(js_name = ticksPerQuarter)]
pub fn ticks_per_quarter() -> u32 {
    sp_midi::tokens::TICKS_PER_QUARTER
}

/// The names `Generator::new` accepts.
#[wasm_bindgen(js_name = modelNames)]
pub fn model_names() -> Vec<String> {
    MODELS.iter().map(|(name, ..)| (*name).into()).collect()
}

#[wasm_bindgen]
pub struct Generator {
    model: EmbeddedModel,
    voice: Voice,
    rng: StdRng,
}

#[wasm_bindgen]
impl Generator {
    /// One of the embedded models, by a name from `modelNames`.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &str, seed: u32) -> Result<Generator, JsError> {
        let (_, weights, config) = MODELS
            .iter()
            .find(|(name, ..)| *name == model)
            .ok_or_else(|| JsError::new(&format!("unknown model {model:?}")))?;
        Self::from_bytes(weights, config, seed)
    }

    /// Any femtoGPT, LSTM or candle transformer checkpoint: its weights file and `model.json`.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(weights: &[u8], config_json: &str, seed: u32) -> Result<Generator, JsError> {
        let model = EmbeddedModel::from_bytes(weights, config_json).map_err(js_error)?;
        Ok(Self {
            model,
            voice: Voice::new(),
            rng: StdRng::seed_from_u64(u64::from(seed)),
        })
    }

    /// A short description, such as "LSTM, 2 layers, 64 context".
    pub fn label(&self) -> String {
        let config = self.model.config();
        format!(
            "{}, {} layers, {} context",
            self.model.label(),
            config.num_layers,
            config.num_tokens
        )
    }

    /// Start again at tick zero with a new seed.
    pub fn reset(&mut self, seed: u32) {
        self.voice = Voice::new();
        self.rng = StdRng::seed_from_u64(u64::from(seed));
    }

    /// Start a new phrase from where the last one ended.
    pub fn restart(&mut self) {
        self.voice.restart();
    }

    /// The tick the next generated event can start at.
    pub fn tick(&self) -> f64 {
        self.voice.tick() as f64
    }

    /// Generate `count` tokens and return the complete notes in them.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        count: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        repetition_penalty: f32,
        density: f32,
    ) -> Result<Vec<u32>, JsError> {
        let sampling = SamplingOptions {
            temperature: temperature.clamp(0.1, 1.5),
            top_k: top_k as usize,
            top_p: top_p.clamp(0.0, 1.0),
            repetition_penalty: repetition_penalty.clamp(1.0, 1.5),
        };
        let shaping =
            DensityShaping::new(density.clamp(-1.0, 1.0), DensityMode::Cap).opening_with_note();
        let events = self
            .voice
            .generate(
                &mut self.model,
                &mut self.rng,
                count.clamp(1, 1024) as usize,
                sampling,
                shaping,
                true,
            )
            .map_err(js_error)?;
        Ok(flatten(&events))
    }
}

fn flatten(events: &[MusicEvent]) -> Vec<u32> {
    let mut out = Vec::with_capacity(events.len() * 4);
    for event in events {
        let tick = event.tick.min(u64::from(u32::MAX)) as u32;
        match event.kind {
            MusicEventKind::NoteOn { pitch, velocity } => {
                let velocity = (velocity.clamp(0.0, 1.0) * 127.0).round().max(1.0) as u32;
                out.extend([tick, 1, u32::from(pitch), velocity]);
            }
            MusicEventKind::NoteOff { pitch } => out.extend([tick, 0, u32::from(pitch), 0]),
            MusicEventKind::Restart => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_generates_events() {
        for name in model_names() {
            let mut generator = Generator::new(&name, 7).unwrap_or_else(|_| panic!("{name}"));
            let mut events = Vec::new();
            for _ in 0..4 {
                events.extend(generator.generate(64, 0.8, 40, 0.92, 1.0, 0.0).unwrap());
            }
            assert_eq!(events.len() % 4, 0);
            assert!(events.chunks(4).any(|e| e[1] == 1), "{name} played nothing");
            assert!(generator.tick() > 0.0);
        }
    }
}
