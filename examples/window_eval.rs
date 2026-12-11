//! Does a model's state hurt once a stream is longer than its training
//! context? Compares ways of feeding the same checkpoint: the state (a
//! transformer's key-value cache, an LSTM's cells) running on, the state rebuilt
//! from the last R tokens whenever the context is full (`rebuild R`,
//! `nn::Refreshed`), and the window recomputed for every token.
//!
//!   cargo run --release --example window_eval -- [--skip-recompute] VAL_DIR CHECKPOINT...
//!
//! Recomputing costs a whole window per token, half an hour for a 1.2M
//! parameter transformer; `--skip-recompute` leaves it out.
//!
//! Prints the mean loss on real held-out streams, split by how far into the
//! stream the token is, so no sampling is involved.

use sp_midi::codec::CodecSpec;
use sp_midi::metrics::token_files;
use sp_midi::nn::lstm_cpu::LstmCpu;
use sp_midi::nn::transformer_cpu::TransformerCpu;
use sp_midi::nn::{read_config, Core, IncrementalModel, Refreshed};
use std::path::Path;

const LENGTH: usize = 513;
const STREAMS: usize = 60;

fn loss(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|x| f64::from(x - max).exp()).sum();
    total.ln() - f64::from(logits[target] - max)
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let recompute = !args.iter().any(|arg| arg == "--skip-recompute");
    args.retain(|arg| arg != "--skip-recompute");
    let dir = Path::new(&args[0]);
    let codec = CodecSpec::for_tokens_dir(dir)?.build()?;
    let mut streams = Vec::new();
    for path in token_files(&[dir.to_path_buf()])? {
        let text = std::fs::read_to_string(path)?;
        let tokens = codec.parse(&text).map_err(anyhow::Error::msg)?;
        if tokens.len() >= LENGTH {
            streams.push(tokens[..LENGTH].to_vec());
        }
        if streams.len() == STREAMS {
            break;
        }
    }
    println!(
        "{:48} {:>12} {:>12} {:>12}",
        "", "token 1-64", "65-128", "129-512"
    );
    for checkpoint in &args[1..] {
        let path = Path::new(checkpoint);
        let config = read_config(path)?;
        let load = || -> anyhow::Result<Box<dyn IncrementalModel>> {
            Ok(match config.core {
                Core::Lstm => Box::new(LstmCpu::load(path)?),
                _ => Box::new(TransformerCpu::load(path)?),
            })
        };
        let context = config.num_tokens;
        let modes = [
            ("runs on".to_string(), None),
            (format!("rebuild {}", context / 2), Some(context / 2)),
            (
                format!("rebuild {}", context * 3 / 4),
                Some(context * 3 / 4),
            ),
            ("recompute".to_string(), Some(context - 1)),
        ];
        let modes = modes.into_iter().take(if recompute { 4 } else { 3 });
        for (label, rebuild) in modes {
            let mut model = match rebuild {
                None => load()?,
                Some(keep) => Box::new(Refreshed::keeping(load()?, keep)),
            };
            let mut sums = [(0.0, 0usize); 3];
            for stream in &streams {
                model.reset();
                for at in 0..LENGTH - 1 {
                    let value = loss(&model.push(stream[at])?, stream[at + 1]);
                    let bucket = match at {
                        0..=63 => 0,
                        64..=127 => 1,
                        _ => 2,
                    };
                    sums[bucket].0 += value;
                    sums[bucket].1 += 1;
                }
            }
            let mean = |i: usize| sums[i].0 / sums[i].1 as f64;
            let name = &checkpoint[checkpoint.len().saturating_sub(30)..];
            println!(
                "{name:30} {label:17} {:12.3} {:12.3} {:12.3}",
                mean(0),
                mean(1),
                mean(2)
            );
        }
    }
    Ok(())
}
