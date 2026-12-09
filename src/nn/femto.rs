//! femtoGPT behind [`LanguageModel`].

use anyhow::Result;
use femto_gpt::gpt::GPT;
use femto_gpt::graph::CpuGraph;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::path::Path;

use super::LanguageModel;
use crate::model::{build_model, load_checkpoint, ModelConfig};

pub struct FemtoModel {
    gpt: GPT<CpuGraph>,
    config: ModelConfig,
    rng: StdRng,
}

impl FemtoModel {
    pub fn new(gpt: GPT<CpuGraph>, config: ModelConfig) -> Self {
        Self {
            gpt,
            config,
            rng: StdRng::seed_from_u64(0),
        }
    }

    pub fn load(checkpoint: &Path) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        let mut gpt = build_model(&mut StdRng::seed_from_u64(config.seed), &config)?;
        load_checkpoint(&mut gpt, checkpoint)?;
        Ok(Self::new(gpt, config))
    }
}

impl LanguageModel for FemtoModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        // femtoGPT only exposes logits through its sampler hook: run one
        // step and keep what the sampler sees.
        let mut captured = Vec::new();
        self.gpt.infer_with_sampler(
            &mut self.rng,
            tokens,
            1,
            |_| {},
            |_, logits| {
                captured = logits.to_vec();
                Ok(0)
            },
        )?;
        Ok(captured)
    }
}
