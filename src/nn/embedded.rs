//! Models the plugin can embed, behind one streaming call.
//!
//! The plugin builds without candle, so this covers the cores that run
//! without it: femtoGPT (stripped `.bin`), the LSTM (`lstm_cpu`) and the candle
//! transformer (`transformer_cpu`). All are loaded from bytes and the config JSON, and `infer_with_sampler` behaves like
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
