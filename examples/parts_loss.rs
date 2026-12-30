//! Does hearing the right input help a trained accompanist? Scores the same made-up
//! notes of each held-out song twice: after the song's own input, and after another
//! song's (the `-other` directories).
//!
//!   cargo run --release --example parts_loss -- data/parts/val CHECKPOINT [--songs N]
//!
//! Loss is per scored token, over the first context's worth of each stream, up to
//! where the shorter of the two ends. "gain" is the mean over songs of the loss with
//! the other input less the loss with the right one, with its standard error, and
//! "better" the share of songs where the right input wins.

use rayon::prelude::*;
use sp_midi::codec::{Codec, CodecSpec, FramesCodec};
use sp_midi::nn::embedded::EmbeddedModel;
use std::path::{Path, PathBuf};

/// The scored tokens in order, with their loss.
fn losses(
    model: &mut EmbeddedModel,
    codec: &FramesCodec,
    path: &Path,
) -> anyhow::Result<Vec<(usize, f64)>> {
    let mut tokens = codec
        .parse(&std::fs::read_to_string(path)?)
        .map_err(anyhow::Error::msg)?;
    tokens.truncate(model.config().num_tokens);
    let scored = codec.scored(&tokens).unwrap_or(vec![true; tokens.len()]);
    let core = model.incremental().expect("a model that plays live");
    core.reset();
    let mut out = Vec::new();
    for at in 0..tokens.len().saturating_sub(1) {
        let logits = core.push(tokens[at])?;
        let next = tokens[at + 1];
        if scored[at + 1] {
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
            out.push((next, sum.ln() - f64::from(logits[next] - max)));
        }
    }
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut limit = 200;
    if let Some(at) = args.iter().position(|arg| arg == "--songs") {
        limit = args[at + 1].parse()?;
        args.drain(at..at + 2);
    }
    let [val, checkpoint] = &args[..] else {
        anyhow::bail!("give the val directory and a checkpoint");
    };
    let (val, checkpoint) = (PathBuf::from(val), PathBuf::from(checkpoint));
    let weights = std::fs::read(&checkpoint)?;
    let config = std::fs::read_to_string(checkpoint.with_extension("json"))?;
    println!("mode   input    right  other   gain  (s.e.)  better  songs");
    for mode in ["live", "loop"] {
        for input in ["melody", "bass", "chords"] {
            let right = val.join(format!("{mode}-{input}"));
            let other = val.join(format!("{mode}-{input}-other"));
            let CodecSpec::Frames(spec) = CodecSpec::for_tokens_dir(&right)? else {
                anyhow::bail!("not a frames directory");
            };
            let codec = FramesCodec::new(spec)?;
            let mut names: Vec<_> = std::fs::read_dir(&right)?
                .map(|entry| Ok(entry?.file_name()))
                .collect::<std::io::Result<Vec<_>>>()?;
            names.retain(|name| name.to_string_lossy().ends_with(".tok"));
            names.sort();
            names.truncate(limit);
            let pairs = names
                .par_iter()
                .map_init(
                    || EmbeddedModel::from_bytes(&weights, &config).expect("checkpoint"),
                    |model, name| {
                        let a = losses(model, &codec, &right.join(name))?;
                        let b = losses(model, &codec, &other.join(name))?;
                        let count = a.len().min(b.len());
                        anyhow::ensure!(
                            a.iter().zip(&b).all(|(a, b)| a.0 == b.0),
                            "{name:?}: the two aren't the same song"
                        );
                        let mean = |x: &[(usize, f64)]| {
                            x[..count].iter().map(|x| x.1).sum::<f64>() / count as f64
                        };
                        Ok((count > 0).then(|| (mean(&a), mean(&b))))
                    },
                )
                .collect::<anyhow::Result<Vec<_>>>()?;
            let pairs: Vec<(f64, f64)> = pairs.into_iter().flatten().collect();
            let n = pairs.len() as f64;
            let mean = |f: &dyn Fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / n;
            let gain = mean(&|p| p.1 - p.0);
            let spread = mean(&|p| (p.1 - p.0 - gain).powi(2));
            println!(
                "{mode:6} {input:7} {:6.3} {:6.3} {gain:6.3} ({:.3}) {:6.0}% {n:6}",
                mean(&|p| p.0),
                mean(&|p| p.1),
                (spread / (n - 1.0)).sqrt(),
                100.0 * mean(&|p| f64::from(u8::from(p.0 < p.1))),
            );
        }
    }
    Ok(())
}
