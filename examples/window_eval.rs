//! Does a model's state hurt once a stream is longer than its training
//! context? Compares ways of feeding the same checkpoint: the state (a
//! transformer's key-value cache, an LSTM's cells) running on, the state rebuilt
//! from the last R tokens whenever the context is full (`rebuild R`,
//! `nn::Refreshed`), and the window recomputed for every token.
//!
//!   cargo run --release --example window_eval -- [--skip-recompute] \
//!       [--streams N] [--length L] VAL_DIR CHECKPOINT...
//!
//! Recomputing costs a whole window per token, half an hour for a 1.2M
//! parameter transformer; `--skip-recompute` leaves it out. Streams shorter
//! than `--length` (default 513) are skipped; the first `--streams` (default
//! 60) of the rest are used, spread over all cores.
//!
//! Prints the mean loss on real held-out streams, split by how far into the
//! stream the token is, so no sampling is involved.

use rayon::prelude::*;
use sp_midi::codec::CodecSpec;
use sp_midi::metrics::token_files;
use sp_midi::nn::lstm_cpu::LstmCpu;
use sp_midi::nn::transformer_cpu::TransformerCpu;
use sp_midi::nn::{read_config, Core, IncrementalModel, Refreshed};
use std::path::Path;

/// Where each band of stream positions ends (exclusive), in tokens predicted.
const BANDS: [(usize, &str); 4] = [
    (64, "1-64"),
    (128, "65-128"),
    (512, "129-512"),
    (1024, "513-1024"),
];

fn loss(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|x| f64::from(x - max).exp()).sum();
    total.ln() - f64::from(logits[target] - max)
}

fn take_flag(args: &mut Vec<String>, flag: &str, default: usize) -> anyhow::Result<usize> {
    match args.iter().position(|arg| arg == flag) {
        Some(at) => {
            let value = args.remove(at + 1).parse()?;
            args.remove(at);
            Ok(value)
        }
        None => Ok(default),
    }
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let recompute = !args.iter().any(|arg| arg == "--skip-recompute");
    args.retain(|arg| arg != "--skip-recompute");
    let wanted = take_flag(&mut args, "--streams", 60)?;
    let length = take_flag(&mut args, "--length", 513)?;
    let dir = Path::new(&args[0]);
    let codec = CodecSpec::for_tokens_dir(dir)?.build()?;
    let mut streams = Vec::new();
    for path in token_files(&[dir.to_path_buf()])? {
        let text = std::fs::read_to_string(path)?;
        let tokens = codec.parse(&text).map_err(anyhow::Error::msg)?;
        if tokens.len() >= length {
            streams.push(tokens[..length].to_vec());
        }
        if streams.len() == wanted {
            break;
        }
    }
    let bands: Vec<_> = BANDS
        .iter()
        .enumerate()
        .filter(|(i, _)| *i == 0 || BANDS[i - 1].0 < length - 1)
        .map(|(_, band)| *band)
        .collect();
    print!("{} streams of {length} tokens\n{:48}", streams.len(), "");
    for (_, label) in &bands {
        print!(" {label:>9}");
    }
    println!();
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
            let open = || -> anyhow::Result<Box<dyn IncrementalModel>> {
                Ok(match rebuild {
                    None => load()?,
                    Some(keep) => Box::new(Refreshed::keeping(load()?, keep)),
                })
            };
            let per_stream = streams
                .par_iter()
                .map(|stream| -> anyhow::Result<Vec<(f64, usize)>> {
                    let mut model = open()?;
                    let mut sums = vec![(0.0, 0usize); bands.len()];
                    for at in 0..stream.len() - 1 {
                        let value = loss(&model.push(stream[at])?, stream[at + 1]);
                        let band = bands
                            .iter()
                            .position(|(end, _)| at < *end)
                            .unwrap_or(bands.len() - 1);
                        sums[band].0 += value;
                        sums[band].1 += 1;
                    }
                    Ok(sums)
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let name = &checkpoint[checkpoint.len().saturating_sub(30)..];
            print!("{name:30} {label:17}");
            for band in 0..bands.len() {
                let (total, count) = per_stream.iter().fold((0.0, 0), |acc, sums| {
                    (acc.0 + sums[band].0, acc.1 + sums[band].1)
                });
                print!(" {:9.3}", total / count.max(1) as f64);
            }
            println!();
        }
    }
    Ok(())
}
