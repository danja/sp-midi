//! Reusable runtime primitives for streaming generation from a checkpoint.
//!
//! The CLI harness generates a whole token sequence before decoding it. A live
//! instrument needs to decode pairs as they arrive, so this module provides a
//! model loader that works from bytes (for embedded checkpoints) and a small
//! pair-state decoder. The decoder deliberately mirrors `repair_tokens`: only
//! complete `(note|rest, duration)` pairs produce musical events.

use anyhow::{Context, Result};
use femto_gpt::gpt::{TrainingState, GPT};
use femto_gpt::graph::CpuGraph;
use femto_gpt::optimizer::OptimizerState;
use femto_gpt::tensor::Tensor;
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::model::{build_model, ModelConfig};
use crate::tokens::{
    BOS_ID, DURATION_ID_START, DURATION_TICKS, EOS_ID, NOTE_ID_START, REST_ID, VOCAB_SIZE,
};

/// One musical action produced while streaming tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MusicEventKind {
    /// A note starts at the current stream tick.
    NoteOn { pitch: u8, velocity: f32 },
    /// A previously started note ends at the current stream tick.
    NoteOff { pitch: u8 },
    /// `<EOS>` was emitted; the stream restarts at tick zero.
    Restart,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MusicEvent {
    /// Position in normalized 96-ticks-per-quarter notes.
    pub tick: u64,
    pub kind: MusicEventKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    Note(u8),
    Rest,
}

/// Streaming equivalent of [`crate::tokens::repair_tokens`].
///
/// Feed every token from `GPT::infer`'s callback into `push()`. Incomplete pairs
/// at the tail are simply dropped, which is why a generated stream is always a
/// sequence of complete musical events.
#[derive(Debug, Default)]
pub struct StreamingDecoder {
    tick: u64,
    pending: Option<Pending>,
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    fn reset(&mut self) {
        self.tick = 0;
        self.pending = None;
    }

    /// Consume one token ID, appending any complete musical events.
    pub fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        match token {
            BOS_ID => self.reset(),
            EOS_ID => {
                out.push(MusicEvent {
                    tick: self.tick,
                    kind: MusicEventKind::Restart,
                });
                self.reset();
            }
            REST_ID => self.pending = Some(Pending::Rest),
            token if (NOTE_ID_START..DURATION_ID_START).contains(&token) => {
                self.pending = Some(Pending::Note((token - NOTE_ID_START) as u8));
            }
            token if (DURATION_ID_START..VOCAB_SIZE).contains(&token) => {
                if let Some(pending) = self.pending.take() {
                    let ticks = u64::from(DURATION_TICKS[token - DURATION_ID_START]);
                    if let Pending::Note(pitch) = pending {
                        out.push(MusicEvent {
                            tick: self.tick,
                            kind: MusicEventKind::NoteOn {
                                pitch,
                                velocity: 0.8,
                            },
                        });
                        out.push(MusicEvent {
                            tick: self.tick + ticks,
                            kind: MusicEventKind::NoteOff { pitch },
                        });
                    }
                    self.tick += ticks;
                }
                // A duration without a note/rest is dropped, as in repair_tokens.
            }
            _ => {}
        }
    }
}

/// Weight-only checkpoint: the same tensor map as `TrainingState`, without the
/// AdamW momentum/velocity tensors. About 0.85 MB instead of 2.6 MB.
#[derive(Deserialize, Serialize)]
struct InferenceWeights {
    tensors: HashMap<String, Tensor<f32>>,
}

/// Build a CPU model from an embedded checkpoint and its JSON config sidecar.
///
/// Optimizer state is deliberately ignored: an inference engine never needs the
/// AdamW moments, and `load_optimizer = false` keeps the load cheap. Both the
/// stripped `InferenceWeights` format and a full `TrainingState` are accepted.
/// The model is returned by value so the caller can keep it on the thread that
/// created it (femtoGPT's `CpuGraph` contains non-`Send` function objects).
pub fn model_from_bytes(
    checkpoint: &[u8],
    config_json: &str,
) -> Result<(GPT<CpuGraph>, ModelConfig)> {
    let config: ModelConfig =
        serde_json::from_str(config_json).context("parsing embedded model config")?;
    config.validate()?;
    let tensors = match bincode::deserialize::<InferenceWeights>(checkpoint) {
        Ok(weights) => weights.tensors,
        Err(_) => {
            bincode::deserialize::<TrainingState>(checkpoint)
                .context("decoding embedded checkpoint")?
                .tensors
        }
    };
    let state = TrainingState {
        tensors,
        optimizer: OptimizerState::default(),
    };

    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut model = build_model(&mut rng, &config).context("building embedded model")?;
    model
        .set_training_state(state, false)
        .context("loading embedded weights")?;
    model.sync()?;
    Ok((model, config))
}

/// Export a training checkpoint as a smaller inference-only checkpoint, with a
/// copy of its JSON config sidecar. This is what the VST3 plugin embeds.
pub fn write_inference_checkpoint(input: &Path, output: &Path) -> Result<()> {
    let bytes =
        fs::read(input).with_context(|| format!("reading checkpoint {}", input.display()))?;
    let state: TrainingState =
        bincode::deserialize(&bytes).context("decoding training checkpoint")?;
    let weights = InferenceWeights {
        tensors: state.tensors,
    };
    let encoded = bincode::serialize(&weights).context("encoding inference checkpoint")?;

    let sidecar = input.with_extension("json");
    let config_json = fs::read_to_string(&sidecar)
        .with_context(|| format!("reading checkpoint config {}", sidecar.display()))?;
    serde_json::from_str::<ModelConfig>(&config_json)?.validate()?;

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(output, encoded)
        .with_context(|| format!("writing inference checkpoint {}", output.display()))?;
    let target_sidecar = output.with_extension("json");
    fs::write(&target_sidecar, config_json.as_bytes())
        .with_context(|| format!("writing {}", target_sidecar.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::{DURATION_ID_START, NOTE_ID_START};

    fn push_all(decoder: &mut StreamingDecoder, tokens: &[usize]) -> Vec<MusicEvent> {
        let mut events = Vec::new();
        for token in tokens {
            decoder.push(*token, &mut events);
        }
        events
    }

    #[test]
    fn decodes_note_rest_and_duration_pairs() {
        let tokens = [
            BOS_ID,
            NOTE_ID_START + 60,
            DURATION_ID_START + 12, // 96 ticks
            REST_ID,
            DURATION_ID_START + 4, // 6 ticks
            NOTE_ID_START + 67,
            DURATION_ID_START + 5, // 8 ticks
        ];
        let events = push_all(&mut StreamingDecoder::new(), &tokens);
        assert_eq!(events.len(), 4);
        assert_eq!(events[0].tick, 0);
        assert_eq!(
            events[0].kind,
            MusicEventKind::NoteOn {
                pitch: 60,
                velocity: 0.8
            }
        );
        assert_eq!(events[1].tick, 96);
        assert_eq!(events[1].kind, MusicEventKind::NoteOff { pitch: 60 });
        assert_eq!(events[2].tick, 102);
        assert_eq!(
            events[2].kind,
            MusicEventKind::NoteOn {
                pitch: 67,
                velocity: 0.8
            }
        );
        assert_eq!(events[3].tick, 110);
        assert_eq!(events[3].kind, MusicEventKind::NoteOff { pitch: 67 });
    }

    #[test]
    fn inference_checkpoint_round_trip() {
        let base = std::env::temp_dir().join(format!("sp-midi-runtime-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let config = ModelConfig::default();
        let mut rng = StdRng::seed_from_u64(config.seed);
        let mut model = build_model(&mut rng, &config).unwrap();
        let full = base.join("model.bin");
        crate::model::save_checkpoint(&mut model, &config, &full).unwrap();

        let stripped = base.join("inference.bin");
        write_inference_checkpoint(&full, &stripped).unwrap();
        assert!(fs::metadata(&stripped).unwrap().len() < fs::metadata(&full).unwrap().len());

        let config_json = fs::read_to_string(stripped.with_extension("json")).unwrap();
        let (_, loaded_config) =
            model_from_bytes(&fs::read(&stripped).unwrap(), &config_json).unwrap();
        assert_eq!(loaded_config, config);
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn drops_unpaired_tokens_like_repair_tokens() {
        let tokens = [
            BOS_ID,
            NOTE_ID_START + 60,
            NOTE_ID_START + 61, // replaces the unpaired note
            DURATION_ID_START + 2,
            DURATION_ID_START + 3, // bare duration is ignored
        ];
        let events = push_all(&mut StreamingDecoder::new(), &tokens);
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].kind,
            MusicEventKind::NoteOn {
                pitch: 61,
                velocity: 0.8
            }
        );
    }

    #[test]
    fn eos_restarts_the_stream() {
        let tokens = [
            BOS_ID,
            NOTE_ID_START + 60,
            DURATION_ID_START + 1,
            EOS_ID,
            BOS_ID,
            NOTE_ID_START + 64,
            DURATION_ID_START + 1,
        ];
        let events = push_all(&mut StreamingDecoder::new(), &tokens);
        assert!(events
            .iter()
            .any(|event| event.kind == MusicEventKind::Restart));
        assert!(events.iter().any(|event| {
            event.tick == 0
                && event.kind
                    == MusicEventKind::NoteOn {
                        pitch: 64,
                        velocity: 0.8,
                    }
        }));
    }
}
