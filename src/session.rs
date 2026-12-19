//! One generated part, chunk by chunk, on a continuous tick timeline.
//!
//! This is the plugin's per-voice loop as a library type, for front ends that
//! don't need the plugin's threading (the browser build in `wasm/`). A `Voice`
//! keeps the prompt for the next chunk, the streaming decoder and where the
//! decoder's local ticks sit on the shared timeline. `<EOS>` restarts the
//! decoder at tick zero, so the offset moves up to keep the timeline going.

use anyhow::Result;
use rand::Rng;
use std::cell::{Cell, RefCell};

use crate::density::DensityShaping;
use crate::nn::embedded::{Carry, EmbeddedModel};
use crate::runtime::{
    sample_next_token_shaped, MusicEvent, MusicEventKind, SamplingOptions, StreamingDecoder,
};
use crate::tokens::{BOS_ID, VOCAB_SIZE};

pub struct Voice {
    decoder: StreamingDecoder,
    prompt: Vec<usize>,
    tick_offset: u64,
    /// The model state carried between chunks, when `keep_state` is on.
    carry: Option<Carry>,
}

impl Default for Voice {
    fn default() -> Self {
        Self::new()
    }
}

impl Voice {
    pub fn new() -> Self {
        Self {
            decoder: StreamingDecoder::new(),
            prompt: vec![BOS_ID],
            tick_offset: 0,
            carry: None,
        }
    }

    /// Keep the model's state from one chunk to the next instead of
    /// replaying the context every chunk (`embedded::Carry`). Off by default.
    /// The voice keeps its own copy of the model, so use it with one model.
    pub fn keep_state(mut self, on: bool) -> Self {
        self.carry = on.then(Carry::default);
        self
    }

    /// Where the next generated event can start, on the shared timeline.
    pub fn tick(&self) -> u64 {
        self.tick_offset.saturating_add(self.decoder.tick())
    }

    /// Start a new phrase from `<BOS>` at the current position.
    pub fn restart(&mut self) {
        self.tick_offset = self.tick();
        self.decoder = StreamingDecoder::new();
        self.prompt = vec![BOS_ID];
    }

    /// Generate `count` tokens and return the complete note events, with
    /// ticks on the shared timeline. With `self_feedback` the next chunk
    /// continues from the last `num_tokens` tokens; without it each chunk
    /// starts a new phrase.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<R: Rng>(
        &mut self,
        model: &mut EmbeddedModel,
        rng: &mut R,
        count: usize,
        sampling: SamplingOptions,
        shaping: DensityShaping,
        self_feedback: bool,
    ) -> Result<Vec<MusicEvent>> {
        let skip = Cell::new(self.prompt.len());
        let raw: RefCell<Vec<MusicEvent>> = RefCell::new(Vec::new());
        let decoder = RefCell::new(std::mem::take(&mut self.decoder));
        let mut counts = [0u32; VOCAB_SIZE];
        for &token in &self.prompt {
            if token < VOCAB_SIZE {
                counts[token] = counts[token].saturating_add(1);
            }
        }
        let mut last_token = self.prompt.last().copied().unwrap_or(BOS_ID);

        // The callback sees the prompt first; those tokens were decoded with
        // the previous chunk.
        let callback = |token| {
            if skip.get() > 0 {
                skip.set(skip.get() - 1);
                return;
            }
            decoder.borrow_mut().push(token, &mut raw.borrow_mut());
        };
        let sampler = |rng: &mut R, logits: &[f32]| {
            let token =
                sample_next_token_shaped(rng, logits, last_token, &counts, sampling, shaping);
            last_token = token;
            if token < VOCAB_SIZE {
                counts[token] = counts[token].saturating_add(1);
            }
            token
        };
        let generated = match &mut self.carry {
            Some(carry) => {
                carry.infer_with_sampler(model, rng, &self.prompt, count, callback, sampler)
            }
            None => model.infer_with_sampler(rng, &self.prompt, count, callback, sampler),
        };
        self.decoder = decoder.into_inner();
        let generated = generated?;

        let mut saw_eos = false;
        let mut events = Vec::new();
        for event in raw.into_inner() {
            let tick = self.tick_offset.saturating_add(event.tick);
            if matches!(event.kind, MusicEventKind::Restart) {
                self.tick_offset = tick;
                saw_eos = true;
                continue;
            }
            events.push(MusicEvent {
                tick,
                kind: event.kind,
            });
        }

        self.prompt = if saw_eos || !self_feedback {
            vec![BOS_ID]
        } else {
            let from = generated.len().saturating_sub(model.config().num_tokens);
            generated[from..].to_vec()
        };
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density::DensityMode;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    const LSTM: &[u8] = include_bytes!("../plugin/sp-midi-vst3/assets/lstm.safetensors");
    const LSTM_CONFIG: &str = include_str!("../plugin/sp-midi-vst3/assets/lstm.json");

    fn drums() -> SamplingOptions {
        SamplingOptions {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.92,
            repetition_penalty: 1.0,
        }
    }

    #[test]
    fn chunks_continue_one_timeline() {
        let mut model = EmbeddedModel::from_bytes(LSTM, LSTM_CONFIG).unwrap();
        let mut rng = StdRng::seed_from_u64(3);
        let mut voice = Voice::new();
        let shaping = DensityShaping::new(0.0, DensityMode::Cap);
        let mut last_tick = 0;
        let mut notes = 0;
        for _ in 0..6 {
            let start = voice.tick();
            assert!(start >= last_tick);
            let events = voice
                .generate(&mut model, &mut rng, 64, drums(), shaping, true)
                .unwrap();
            for event in &events {
                assert!(event.tick >= start, "event before the chunk start");
                if matches!(event.kind, MusicEventKind::NoteOn { .. }) {
                    notes += 1;
                }
            }
            last_tick = voice.tick();
        }
        assert!(notes > 0);
        assert!(last_tick > 0);
    }

    #[test]
    fn restart_keeps_the_position() {
        let mut model = EmbeddedModel::from_bytes(LSTM, LSTM_CONFIG).unwrap();
        let mut rng = StdRng::seed_from_u64(5);
        let mut voice = Voice::new();
        let shaping = DensityShaping::new(0.0, DensityMode::Cap);
        voice
            .generate(&mut model, &mut rng, 64, drums(), shaping, true)
            .unwrap();
        let before = voice.tick();
        voice.restart();
        assert_eq!(voice.tick(), before);
    }
}
