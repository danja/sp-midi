//! Models the plugin can embed, behind one streaming call.
//!
//! The plugin builds without candle, so this covers the cores that run
//! without it: femtoGPT (stripped `.bin`), the LSTM (`lstm_cpu`) and the candle
//! transformer (`transformer_cpu`). The plugin's own models are all of the last two.
//! All are loaded from bytes and the config JSON, and `infer_with_sampler` behaves like
//! femtoGPT's: the callback sees the prompt first, then each new token, and the
//! result is the prompt followed by the new tokens.

use anyhow::{anyhow, Context, Result};
use femto_gpt::gpt::GPT;
use femto_gpt::graph::CpuGraph;
use rand::Rng;

use super::lstm_cpu::LstmCpu;
use super::transformer_cpu::TransformerCpu;
use super::{Core, IncrementalModel, LanguageModel, Refreshed};
use crate::model::ModelConfig;

pub enum EmbeddedModel {
    Femto(Box<GPT<CpuGraph>>, ModelConfig),
    Lstm(LstmCpu),
    Transformer(Box<Refreshed<TransformerCpu>>),
}

impl EmbeddedModel {
    /// Load from checkpoint bytes, choosing the core from the config's
    /// `core` field (femtoGPT when it's missing).
    pub fn from_bytes(weights: &[u8], config_json: &str) -> Result<Self> {
        let config: ModelConfig =
            serde_json::from_str(config_json).context("parsing embedded model config")?;
        match config.core {
            Core::Femto => {
                let (model, config) = crate::runtime::model_from_bytes(weights, config_json)?;
                Ok(Self::Femto(Box::new(model), config))
            }
            Core::Lstm => {
                config.validate()?;
                Ok(Self::Lstm(LstmCpu::from_bytes(weights, config)?))
            }
            Core::Candle => {
                config.validate()?;
                Ok(Self::Transformer(Box::new(Refreshed::new(
                    TransformerCpu::from_bytes(weights, config)?,
                ))))
            }
        }
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            Self::Femto(_, config) => config,
            Self::Lstm(model) => model.config(),
            Self::Transformer(model) => model.config(),
        }
    }

    /// Token by token, for the cores that can.
    pub fn incremental(&mut self) -> Option<&mut dyn IncrementalModel> {
        match self {
            Self::Femto(..) => None,
            Self::Lstm(model) => Some(model),
            Self::Transformer(model) => Some(model.as_mut()),
        }
    }

    /// A short name for status text.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Femto(..) => "femtoGPT transformer",
            Self::Lstm(_) => "LSTM",
            Self::Transformer(_) => "Transformer",
        }
    }

    pub fn infer_with_sampler<R, F, S>(
        &mut self,
        rng: &mut R,
        prompt: &[usize],
        count: usize,
        callback: F,
        mut sampler: S,
    ) -> Result<Vec<usize>>
    where
        R: Rng,
        F: Fn(usize),
        S: FnMut(&mut R, &[f32]) -> usize,
    {
        match self {
            Self::Femto(model, _) => model
                .infer_with_sampler(rng, prompt, count, callback, |rng, logits| {
                    Ok(sampler(rng, logits))
                })
                .map_err(|error| anyhow!("femtoGPT generation failed: {error:?}")),
            Self::Lstm(model) => infer_incremental(model, rng, prompt, count, callback, sampler),
            Self::Transformer(model) => {
                infer_incremental(model.as_mut(), rng, prompt, count, callback, sampler)
            }
        }
    }
}

impl EmbeddedModel {
    /// Another model with the same weights and a fresh state. femtoGPT has
    /// no state to keep, so it has no copy.
    fn fresh_copy(&self) -> Result<Option<Self>> {
        Ok(match self {
            Self::Femto(..) => None,
            Self::Lstm(model) => {
                let mut copy = model.clone();
                copy.reset();
                Some(Self::Lstm(copy))
            }
            Self::Transformer(model) => Some(Self::Transformer(Box::new(Refreshed::keeping(
                model.model.fresh_copy()?,
                model.keep(),
            )))),
        })
    }
}

/// One voice's model state, kept from one chunk to the next.
///
/// The plugin starts every chunk from a fresh state and replays the last
/// `num_tokens` tokens, which costs a whole context of work per chunk. With a
/// `Carry`, a voice has its own copy of the model, and when the prompt is just
/// that replay of the voice's own last tokens, generation carries on from the
/// state instead. Any other prompt (a new phrase, Follow Input, a seed note)
/// replays as before. An LSTM's state then runs on past the context and a
/// transformer's cache is rebuilt by `Refreshed`, as in a long stream.
#[derive(Default)]
pub struct Carry {
    state: Option<CarryState>,
}

struct CarryState {
    model: EmbeddedModel,
    /// What the last call returned: its prompt and the new tokens.
    fed: Vec<usize>,
    /// Logits after the last of them.
    logits: Vec<f32>,
}

impl Carry {
    /// Forget the state, for a new model or a restarted voice.
    pub fn clear(&mut self) {
        self.state = None;
    }

    /// `EmbeddedModel::infer_with_sampler`, the same callback and result,
    /// carrying the state on when `prompt` is the last `num_tokens` tokens
    /// (or all, if fewer) of what the previous call returned. `model` is only
    /// read: the voice's copy is made from it on first use.
    pub fn infer_with_sampler<R, F, S>(
        &mut self,
        model: &mut EmbeddedModel,
        rng: &mut R,
        prompt: &[usize],
        count: usize,
        callback: F,
        mut sampler: S,
    ) -> Result<Vec<usize>>
    where
        R: Rng,
        F: Fn(usize),
        S: FnMut(&mut R, &[f32]) -> usize,
    {
        anyhow::ensure!(!prompt.is_empty(), "empty prompt");
        if self.state.is_none() {
            match model.fresh_copy()? {
                Some(copy) => {
                    self.state = Some(CarryState {
                        model: copy,
                        fed: Vec::new(),
                        logits: Vec::new(),
                    })
                }
                None => return model.infer_with_sampler(rng, prompt, count, callback, sampler),
            }
        }
        let state = self.state.as_mut().expect("state made above");
        let context = state.model.config().num_tokens;
        let carries = !state.logits.is_empty()
            && prompt.len() == state.fed.len().min(context)
            && state.fed.ends_with(prompt);
        let incremental: &mut dyn IncrementalModel = match &mut state.model {
            EmbeddedModel::Lstm(model) => model,
            EmbeddedModel::Transformer(model) => model.as_mut(),
            EmbeddedModel::Femto(..) => unreachable!("femtoGPT has no copy"),
        };
        let mut logits = std::mem::take(&mut state.logits);
        if carries {
            prompt.iter().for_each(|&token| callback(token));
        } else {
            incremental.reset();
            for &token in prompt {
                callback(token);
                logits = incremental.push(token)?;
            }
        }
        let mut tokens = prompt.to_vec();
        tokens.reserve(count);
        for _ in 0..count {
            let token = sampler(rng, &logits);
            tokens.push(token);
            callback(token);
            logits = incremental.push(token)?;
        }
        state.fed.clone_from(&tokens);
        state.logits = logits;
        Ok(tokens)
    }
}

/// Generation for any `IncrementalModel`, with femtoGPT's callback and return
/// conventions. The state starts from zero and the whole prompt is fed in,
/// so a prompt longer than the training context still works for a recurrent
/// model.
pub fn infer_incremental<M, R, F, S>(
    model: &mut M,
    rng: &mut R,
    prompt: &[usize],
    count: usize,
    callback: F,
    mut sampler: S,
) -> Result<Vec<usize>>
where
    M: IncrementalModel + ?Sized,
    R: Rng,
    F: Fn(usize),
    S: FnMut(&mut R, &[f32]) -> usize,
{
    anyhow::ensure!(!prompt.is_empty(), "empty prompt");
    model.reset();
    let mut logits = Vec::new();
    for &token in prompt {
        callback(token);
        logits = model.push(token)?;
    }
    let mut tokens = prompt.to_vec();
    tokens.reserve(count);
    for _ in 0..count {
        let token = sampler(rng, &logits);
        tokens.push(token);
        callback(token);
        logits = model.push(token)?;
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::BOS_ID;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::cell::RefCell;

    const FEMTO: &[u8] = include_bytes!("../../plugin/sp-midi-vst3/assets/model.bin");
    const FEMTO_CONFIG: &str = include_str!("../../plugin/sp-midi-vst3/assets/model.json");
    const LSTM: &[u8] = include_bytes!("../../plugin/sp-midi-vst3/assets/lstm.safetensors");
    const LSTM_CONFIG: &str = include_str!("../../plugin/sp-midi-vst3/assets/lstm.json");

    fn run(model: &mut EmbeddedModel) -> (Vec<usize>, Vec<usize>) {
        let seen = RefCell::new(Vec::new());
        let mut rng = StdRng::seed_from_u64(1);
        let prompt = [BOS_ID];
        let tokens = model
            .infer_with_sampler(
                &mut rng,
                &prompt,
                12,
                |token| seen.borrow_mut().push(token),
                |_, logits| {
                    logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(id, _)| id)
                        .unwrap()
                },
            )
            .expect("generation");
        (tokens, seen.into_inner())
    }

    #[test]
    fn both_plugin_assets_load_and_follow_the_same_conventions() {
        let mut femto = EmbeddedModel::from_bytes(FEMTO, FEMTO_CONFIG).expect("femto asset");
        let mut lstm = EmbeddedModel::from_bytes(LSTM, LSTM_CONFIG).expect("lstm asset");
        assert!(matches!(femto, EmbeddedModel::Femto(..)));
        assert!(matches!(lstm, EmbeddedModel::Lstm(_)));
        assert_eq!(femto.config().vocab_size, lstm.config().vocab_size);
        for model in [&mut femto, &mut lstm] {
            let (tokens, seen) = run(model);
            assert_eq!(tokens.len(), 13);
            assert_eq!(tokens[0], BOS_ID);
            assert_eq!(
                seen, tokens,
                "callback sees the prompt, then each new token"
            );
        }
    }

    fn greedy(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(id, _)| id)
            .unwrap()
    }

    const TRANSFORMER: &[u8] =
        include_bytes!("../../plugin/sp-midi-vst3/assets/transformer.safetensors");
    const TRANSFORMER_CONFIG: &str =
        include_str!("../../plugin/sp-midi-vst3/assets/transformer.json");

    /// Chunks that carry the state on give what one long run gives.
    #[test]
    fn carried_chunks_match_one_long_run() {
        for (weights, config) in [(LSTM, LSTM_CONFIG), (TRANSFORMER, TRANSFORMER_CONFIG)] {
            let mut model = EmbeddedModel::from_bytes(weights, config).unwrap();
            let context = model.config().num_tokens;
            let mut rng = StdRng::seed_from_u64(1);
            let long = model
                .infer_with_sampler(&mut rng, &[BOS_ID], 3 * context, |_| {}, |_, l| greedy(l))
                .unwrap();
            let mut carry = Carry::default();
            let mut prompt = vec![BOS_ID];
            let mut joined = vec![BOS_ID];
            let replays = std::cell::Cell::new(0);
            for _ in 0..6 {
                let out = carry
                    .infer_with_sampler(
                        &mut model,
                        &mut rng,
                        &prompt,
                        context / 2,
                        |_| replays.set(replays.get() + 1),
                        |_, l| greedy(l),
                    )
                    .unwrap();
                joined.extend_from_slice(&out[prompt.len()..]);
                prompt = out[out.len().saturating_sub(context)..].to_vec();
            }
            assert_eq!(joined, long, "{}", model.label());
            // A different prompt replays from a fresh state.
            let fresh = carry
                .infer_with_sampler(&mut model, &mut rng, &[BOS_ID], 8, |_| {}, |_, l| greedy(l))
                .unwrap();
            assert_eq!(fresh[..], long[..9]);
        }
    }

    #[test]
    fn incremental_generation_matches_the_full_forward_pass() {
        let EmbeddedModel::Lstm(mut lstm) =
            EmbeddedModel::from_bytes(LSTM, LSTM_CONFIG).expect("lstm asset")
        else {
            panic!("not an LSTM");
        };
        let prompt = [BOS_ID, 40, 50];
        let mut rng = StdRng::seed_from_u64(1);
        let mut last = Vec::new();
        infer_incremental(
            &mut lstm,
            &mut rng,
            &prompt,
            1,
            |_| {},
            |_, logits| {
                last = logits.to_vec();
                0
            },
        )
        .unwrap();
        let full = lstm.next_logits(&prompt).unwrap();
        for (a, b) in last.iter().zip(&full) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
