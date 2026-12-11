//! Time per token of models as the plugin and browser run them, through
//! `EmbeddedModel` in plain Rust. `core_latency` times the candle cores.
//!
//!   cargo run --release --example embedded_latency -- CHECKPOINT...

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sp_midi::nn::embedded::EmbeddedModel;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    for checkpoint in std::env::args().skip(1) {
        let path = Path::new(&checkpoint);
        let config = std::fs::read_to_string(path.with_extension("json"))?;
        let mut model = EmbeddedModel::from_bytes(&std::fs::read(path)?, &config)?;
        let mut rng = StdRng::seed_from_u64(1);
        let count = 256;
        let started = Instant::now();
        // Random tokens: the cost doesn't depend on which ones they are.
        model.infer_with_sampler(
            &mut rng,
            &[0],
            count,
            |_| {},
            |rng, logits| rng.gen_range(0..logits.len()),
        )?;
        let micros = started.elapsed().as_secs_f64() * 1e6 / count as f64;
        println!("{checkpoint:60} {micros:8.0} µs/token");
    }
    Ok(())
}
