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
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::codec::Codec;
use crate::model::{build_model, ModelConfig};
use crate::tokens::{
    velocity_bin_value, OnsetPitches, BOS_ID, DURATION_ID_END, DURATION_ID_START, DURATION_TICKS,
    EOS_ID, NOTE_ID_START, PAD_ID, REST_ID, SAME_ID, VELOCITY_ID_START, VOCAB_SIZE,
};

/// Sampling options for grammar-aware generation.
///
/// Temperature is normal softmax temperature (not femtoGPT's legacy CDF cutoff).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: 0.95,
            top_k: 40,
            top_p: 0.92,
            repetition_penalty: 1.08,
        }
    }
}

/// The token grammar is strict: notes are `[S] N V D`, rests are `R D`.
/// Masking at sampling time avoids wasting tokens on invalid sequences.
pub fn token_allowed(last: usize, token: usize) -> bool {
    if token == PAD_ID || token >= VOCAB_SIZE {
        return false;
    }
    // Streams are `<BOS> ... <EOS>`: after `<EOS>` only a new stream may
    // start, `<BOS>` appears nowhere else, and a stream can't be empty.
    // Without this, models sampled runs like `<BOS> <BOS> <EOS> <BOS>`.
    if last == EOS_ID {
        return token == BOS_ID;
    }
    if token == BOS_ID {
        return false;
    }
    if last == BOS_ID && token == EOS_ID {
        return false;
    }
    if last == SAME_ID {
        return (NOTE_ID_START..VELOCITY_ID_START).contains(&token);
    }
    if (NOTE_ID_START..VELOCITY_ID_START).contains(&last) {
        return (VELOCITY_ID_START..DURATION_ID_START).contains(&token);
    }
    if (VELOCITY_ID_START..DURATION_ID_START).contains(&last) || last == REST_ID {
        return (DURATION_ID_START..DURATION_ID_END).contains(&token);
    }
    token == BOS_ID
        || token == EOS_ID
        || token == REST_ID
        || token == SAME_ID
        || (NOTE_ID_START..VELOCITY_ID_START).contains(&token)
}

/// Grammar-aware top-k/top-p sampler for the event codec (used by the plugin).
pub fn sample_next_token<R: Rng>(
    rng: &mut R,
    logits: &[f32],
    last_token: usize,
    counts: &[u32; VOCAB_SIZE],
    options: SamplingOptions,
) -> usize {
    sample_masked(
        rng,
        logits,
        |id| token_allowed(last_token, id),
        counts,
        options,
    )
    .unwrap_or(if token_allowed(last_token, EOS_ID) {
        EOS_ID
    } else {
        DURATION_ID_START
    })
}

/// [`sample_next_token`] with density shaping (tilt bias and length cap).
pub fn sample_next_token_shaped<R: Rng>(
    rng: &mut R,
    logits: &[f32],
    last_token: usize,
    counts: &[u32; VOCAB_SIZE],
    options: SamplingOptions,
    shaping: crate::density::DensityShaping,
) -> usize {
    if shaping.is_off() {
        return sample_next_token(rng, logits, last_token, counts, options);
    }
    let mut shaped = logits.to_vec();
    shaping.shape(last_token, &mut shaped);
    sample_masked(
        rng,
        &shaped,
        |id| token_allowed(last_token, id) && shaping.allows(last_token, id),
        counts,
        options,
    )
    .unwrap_or(if token_allowed(last_token, EOS_ID) {
        EOS_ID
    } else {
        DURATION_ID_START
    })
}

/// Top-k/top-p sampling over the tokens `allowed` accepts, with a repetition
/// penalty from `counts` (one entry per vocabulary ID). `None` if nothing is
/// allowed.
pub fn sample_masked<R: Rng>(
    rng: &mut R,
    logits: &[f32],
    allowed: impl Fn(usize) -> bool,
    counts: &[u32],
    options: SamplingOptions,
) -> Option<usize> {
    let mut candidates: Vec<(usize, f32)> = (0..counts.len())
        .filter(|id| allowed(*id))
        .map(|id| {
            let mut logit = logits.get(id).copied().unwrap_or(f32::NEG_INFINITY);
            if !logit.is_finite() {
                logit = f32::NEG_INFINITY;
            } else if options.repetition_penalty > 1.0 && counts[id] > 0 {
                logit = if logit >= 0.0 {
                    logit / options.repetition_penalty
                } else {
                    logit * options.repetition_penalty
                };
            }
            (id, logit / options.temperature.max(0.05))
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    if options.top_k > 0 && candidates.len() > options.top_k {
        candidates.truncate(options.top_k);
    }

    let max = candidates[0].1;
    if !max.is_finite() {
        return Some(candidates[0].0);
    }
    let fallback = candidates[0].0;
    let mut weights: Vec<f32> = candidates
        .iter()
        .map(|(_, logit)| (*logit - max).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    if options.top_p < 1.0 {
        let limit = total * options.top_p.clamp(0.0, 1.0);
        let mut cumulative = 0.0;
        let mut keep = 1;
        for (index, weight) in weights.iter().enumerate() {
            cumulative += *weight;
            if cumulative >= limit {
                keep = index + 1;
                break;
            }
        }
        candidates.truncate(keep);
        weights.truncate(keep);
    }

    let sum: f32 = weights.iter().sum();
    let mut dice = rng.gen_range(0.0..sum.max(f32::MIN_POSITIVE));
    for ((id, _), weight) in candidates.into_iter().zip(weights) {
        dice -= weight;
        if dice <= 0.0 {
            return Some(id);
        }
    }
    Some(fallback)
}

/// Generate `count` tokens after `prompt`, masking every step with the codec's
/// grammar. Returns prompt plus generated tokens.
pub fn generate_tokens<R: Rng>(
    model: &mut GPT<CpuGraph>,
    codec: &dyn Codec,
    rng: &mut R,
    prompt: &[usize],
    count: usize,
    options: SamplingOptions,
) -> Result<Vec<usize>> {
    let vocab_size = codec.vocab().len();
    let mut grammar = codec.grammar();
    let mut counts = vec![0u32; vocab_size];
    for &token in prompt {
        if grammar.allowed(token) {
            grammar.push(token);
        }
        if token < vocab_size {
            counts[token] = counts[token].saturating_add(1);
        }
    }
    let tokens = model.infer_with_sampler(
        rng,
        prompt,
        count,
        |_| {},
        |rng, logits| {
            let token = sample_masked(rng, logits, |id| grammar.allowed(id), &counts, options)
                .unwrap_or(crate::codec::EOS_ID);
            grammar.push(token);
            counts[token] = counts[token].saturating_add(1);
            Ok(token)
        },
    )?;
    Ok(tokens)
}

pub use crate::codec::{MusicEvent, MusicEventKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    Note {
        pitch: u8,
        velocity: Option<u8>,
        same_onset: bool,
    },
    Rest,
}

/// Streaming equivalent of [`crate::tokens::repair_tokens`].
///
/// Feed every token from `GPT::infer`'s callback into `push()`. Incomplete note
/// triples or rest pairs at the tail are simply dropped.
#[derive(Debug, Default)]
pub struct StreamingDecoder {
    tick: u64,
    pending: Option<Pending>,
    /// An `S` prefix was seen: the next note does not advance the tick.
    same_onset: bool,
    /// Pitches already started at the current tick, to drop repeated hits.
    struck: OnsetPitches,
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
        self.same_onset = false;
        self.struck = OnsetPitches::default();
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
            SAME_ID => {
                self.pending = None;
                self.same_onset = true;
            }
            REST_ID => {
                self.pending = Some(Pending::Rest);
                self.same_onset = false;
            }
            token if (NOTE_ID_START..VELOCITY_ID_START).contains(&token) => {
                self.pending = Some(Pending::Note {
                    pitch: (token - NOTE_ID_START) as u8,
                    velocity: None,
                    same_onset: std::mem::take(&mut self.same_onset),
                });
            }
            token if (VELOCITY_ID_START..DURATION_ID_START).contains(&token) => {
                if let Some(Pending::Note {
                    pitch, same_onset, ..
                }) = self.pending
                {
                    self.pending = Some(Pending::Note {
                        pitch,
                        velocity: Some((token - VELOCITY_ID_START) as u8),
                        same_onset,
                    });
                }
            }
            token if (DURATION_ID_START..DURATION_ID_END).contains(&token) => {
                self.same_onset = false;
                if let Some(pending) = self.pending.take() {
                    let ticks = u64::from(DURATION_TICKS[token - DURATION_ID_START]);
                    let mut advance = true;
                    match pending {
                        Pending::Note {
                            pitch,
                            velocity,
                            same_onset,
                        } => {
                            advance = !same_onset;
                            if self.struck.insert(self.tick, pitch) {
                                let velocity = velocity
                                    .map(|v| velocity_bin_value(v as usize))
                                    .unwrap_or(80);
                                out.push(MusicEvent {
                                    tick: self.tick,
                                    kind: MusicEventKind::NoteOn {
                                        pitch,
                                        velocity: velocity as f32 / 127.0,
                                    },
                                });
                                out.push(MusicEvent {
                                    tick: self.tick + ticks,
                                    kind: MusicEventKind::NoteOff { pitch },
                                });
                            }
                        }
                        Pending::Rest => {}
                    }
                    if advance {
                        self.tick += ticks;
                    }
                }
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

/// The velocity a generated note is played at, 0-1. With `use_model` it is
/// the velocity the model picked, scaled by `setting`; without, `setting`
/// itself, as the plugin did before it used the model's velocities. Never 0,
/// which MIDI reads as a note-off.
pub fn note_velocity(model: f32, setting: f32, use_model: bool) -> f32 {
    let setting = if setting.is_finite() {
        setting.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let value = if use_model {
        model.clamp(0.0, 1.0) * setting
    } else {
        setting
    };
    value.max(1.0 / 127.0)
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
    fn decodes_note_rest_and_duration_triples() {
        let tokens = [
            BOS_ID,
            NOTE_ID_START + 60,
            VELOCITY_ID_START + 6,
            DURATION_ID_START + 12, // 96 ticks
            REST_ID,
            DURATION_ID_START + 4, // 6 ticks
            NOTE_ID_START + 67,
            VELOCITY_ID_START + 4,
            DURATION_ID_START + 5, // 8 ticks
        ];
        let events = push_all(&mut StreamingDecoder::new(), &tokens);
        assert_eq!(events.len(), 4);
        assert_eq!(events[0].tick, 0);
        assert_eq!(
            events[0].kind,
            MusicEventKind::NoteOn {
                pitch: 60,
                velocity: velocity_bin_value(6) as f32 / 127.0
            }
        );
        assert_eq!(events[1].tick, 96);
        assert_eq!(events[1].kind, MusicEventKind::NoteOff { pitch: 60 });
        assert_eq!(events[2].tick, 102);
        assert_eq!(
            events[2].kind,
            MusicEventKind::NoteOn {
                pitch: 67,
                velocity: velocity_bin_value(4) as f32 / 127.0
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
            NOTE_ID_START + 60, // missing V,D - replaced
            NOTE_ID_START + 61,
            VELOCITY_ID_START + 5,
            DURATION_ID_START + 2,
            DURATION_ID_START + 3, // bare duration is ignored
        ];
        let events = push_all(&mut StreamingDecoder::new(), &tokens);
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].kind,
            MusicEventKind::NoteOn {
                pitch: 61,
                velocity: velocity_bin_value(5) as f32 / 127.0
            }
        );
    }

    #[test]
    fn eos_restarts_the_stream() {
        let tokens = [
            BOS_ID,
            NOTE_ID_START + 60,
            VELOCITY_ID_START + 4,
            DURATION_ID_START + 1,
            EOS_ID,
            BOS_ID,
            NOTE_ID_START + 64,
            VELOCITY_ID_START + 4,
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
                        velocity: velocity_bin_value(4) as f32 / 127.0,
                    }
        }));
    }

    #[test]
    fn sampler_grammar_requires_note_velocity_duration_triples() {
        assert!(token_allowed(BOS_ID, NOTE_ID_START));
        assert!(token_allowed(BOS_ID, REST_ID));
        assert!(token_allowed(NOTE_ID_START, VELOCITY_ID_START));
        assert!(!token_allowed(NOTE_ID_START, DURATION_ID_START));
        assert!(token_allowed(VELOCITY_ID_START, DURATION_ID_START));
        assert!(token_allowed(REST_ID, DURATION_ID_START));
        assert!(!token_allowed(NOTE_ID_START, NOTE_ID_START));
        assert!(token_allowed(DURATION_ID_START, NOTE_ID_START));
        assert!(!token_allowed(DURATION_ID_START, DURATION_ID_START));
        assert!(!token_allowed(BOS_ID, PAD_ID));
        assert!(!token_allowed(BOS_ID, VOCAB_SIZE));
    }

    #[test]
    fn sampler_respects_top_k_and_repetition_penalty() {
        let counts = [0u32; VOCAB_SIZE];
        let options = SamplingOptions {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
        };
        let mut logits = vec![f32::NEG_INFINITY; VOCAB_SIZE];
        logits[NOTE_ID_START] = 5.0;
        logits[NOTE_ID_START + 1] = 4.0;
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..16 {
            assert_eq!(
                sample_next_token(&mut rng, &logits, BOS_ID, &counts, options),
                NOTE_ID_START
            );
        }

        let mut counts = [0u32; VOCAB_SIZE];
        counts[NOTE_ID_START] = 20;
        let options = SamplingOptions {
            repetition_penalty: 1.5,
            top_k: 0,
            ..options
        };
        logits[NOTE_ID_START + 1] = 5.0;
        assert_eq!(
            sample_next_token(&mut rng, &logits, BOS_ID, &counts, options),
            NOTE_ID_START + 1
        );
    }

    #[test]
    fn same_onset_prefix_does_not_advance_the_stream() {
        use crate::tokens::SAME_ID;
        let mut decoder = StreamingDecoder::new();
        let mut events = Vec::new();
        for token in [
            BOS_ID,
            SAME_ID,
            NOTE_ID_START + 36,
            VELOCITY_ID_START + 6,
            DURATION_ID_START + 10, // 48 ticks
            NOTE_ID_START + 42,
            VELOCITY_ID_START + 5,
            DURATION_ID_START + 10,
            NOTE_ID_START + 42,
            VELOCITY_ID_START + 4,
            DURATION_ID_START + 10,
        ] {
            decoder.push(token, &mut events);
        }
        let ons: Vec<(u64, u8)> = events
            .iter()
            .filter_map(|e| match e.kind {
                MusicEventKind::NoteOn { pitch, .. } => Some((e.tick, pitch)),
                _ => None,
            })
            .collect();
        assert_eq!(ons, vec![(0, 36), (0, 42), (48, 42)]);
        assert_eq!(decoder.tick(), 96);
        assert!(token_allowed(SAME_ID, NOTE_ID_START));
        assert!(!token_allowed(SAME_ID, REST_ID));
        assert!(token_allowed(DURATION_ID_START, SAME_ID));
        assert!(!token_allowed(NOTE_ID_START, SAME_ID));
    }

    #[test]
    fn embedded_plugin_checkpoint_matches_vocabulary() {
        // The plugin embeds this asset; a vocabulary bump must refresh it.
        let checkpoint = include_bytes!("../plugin/sp-midi-vst3/assets/model.bin");
        let config = include_str!("../plugin/sp-midi-vst3/assets/model.json");
        let (_, config) = model_from_bytes(checkpoint, config).expect("plugin asset loads");
        assert_eq!(config.vocab_size, VOCAB_SIZE);
    }

    #[test]
    fn streaming_decoder_drops_repeated_hit_in_a_group() {
        use crate::tokens::SAME_ID;
        let mut decoder = StreamingDecoder::new();
        let mut events = Vec::new();
        for token in [
            BOS_ID,
            SAME_ID,
            NOTE_ID_START + 36,
            VELOCITY_ID_START + 6,
            DURATION_ID_START + 8,
            NOTE_ID_START + 36,
            VELOCITY_ID_START + 2,
            DURATION_ID_START + 8, // 24 ticks
            NOTE_ID_START + 36,
            VELOCITY_ID_START + 6,
            DURATION_ID_START + 8,
        ] {
            decoder.push(token, &mut events);
        }
        let ons: Vec<u64> = events
            .iter()
            .filter(|e| matches!(e.kind, MusicEventKind::NoteOn { .. }))
            .map(|e| e.tick)
            .collect();
        assert_eq!(ons, vec![0, 24]);
        assert_eq!(decoder.tick(), 48);
    }

    #[test]
    fn stream_boundaries_are_strict() {
        assert!(token_allowed(EOS_ID, BOS_ID));
        assert!(!token_allowed(EOS_ID, NOTE_ID_START));
        assert!(!token_allowed(EOS_ID, EOS_ID));
        assert!(!token_allowed(BOS_ID, BOS_ID));
        assert!(!token_allowed(BOS_ID, EOS_ID));
        assert!(token_allowed(BOS_ID, REST_ID));
        assert!(!token_allowed(DURATION_ID_START, BOS_ID));
        assert!(token_allowed(DURATION_ID_START, EOS_ID));
    }

    #[test]
    fn note_velocity_follows_the_model_or_the_setting() {
        assert_eq!(note_velocity(0.5, 1.0, true), 0.5);
        assert_eq!(note_velocity(0.5, 0.5, true), 0.25);
        assert_eq!(note_velocity(0.5, 0.8, false), 0.8);
        assert_eq!(note_velocity(2.0, 3.0, true), 1.0);
        assert!(note_velocity(0.5, 0.0, true) > 0.0);
        assert!(note_velocity(0.0, 1.0, true) > 0.0);
    }
}
