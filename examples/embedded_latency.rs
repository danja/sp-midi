//! Time per token of models as the plugin and browser run them, through
//! `EmbeddedModel` in plain Rust. `core_latency` times the candle cores.
//!
//!   cargo run --release --example embedded_latency -- CHECKPOINT...
//!
//! "per token" is 256 tokens generated from `<BOS>`. "chunk" is one plugin
//! chunk without Keep State: replay a whole context, then generate 64 tokens.
//! "kept" is the same chunk with Keep State, where the replay is skipped.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sp_midi::nn::embedded::{Carry, EmbeddedModel};
use std::path::Path;
use std::time::Instant;

const CHUNK: usize = 64;

fn main() -> anyhow::Result<()> {
    for checkpoint in std::env::args().skip(1) {
        let path = Path::new(&checkpoint);
        let config = std::fs::read_to_string(path.with_extension("json"))?;
        let mut model = EmbeddedModel::from_bytes(&std::fs::read(path)?, &config)?;
        let mut rng = StdRng::seed_from_u64(1);
        // Random tokens: the cost doesn't depend on which ones they are.
        let mut sampler = |rng: &mut StdRng, logits: &[f32]| rng.gen_range(0..logits.len());
        let count = 256;
        let started = Instant::now();
        model.infer_with_sampler(&mut rng, &[0], count, |_| {}, &mut sampler)?;
        let per_token = started.elapsed().as_secs_f64() * 1e6 / count as f64;

        let context = model.config().num_tokens;
        let prompt: Vec<usize> = (0..context).map(|_| rng.gen_range(0..100)).collect();
        let rounds = 4;
        let started = Instant::now();
        for _ in 0..rounds {
            model.infer_with_sampler(&mut rng, &prompt, CHUNK, |_| {}, &mut sampler)?;
        }
        let chunk = started.elapsed().as_secs_f64() * 1e3 / rounds as f64;

        // Keep State: the first chunk replays, the ones after carry on.
        let mut carry = Carry::default();
        let mut tail = prompt.clone();
        let mut kept = 0.0;
        for round in 0..=rounds {
            let started = Instant::now();
            let fed = carry.infer_with_sampler(
                &mut model,
                &mut rng,
                &tail,
                CHUNK,
                |_| {},
                &mut sampler,
            )?;
            if round > 0 {
                kept += started.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            }
            tail = fed[fed.len() - context.min(fed.len())..].to_vec();
        }
        println!(
            "{checkpoint:60} {per_token:6.0} µs/token  chunk {chunk:6.1} ms  kept {kept:6.1} ms  (context {context})"
        );
    }
    Ok(())
}
