//! Per-token inference cost of each model core, as the plugin would see it:
//! stream N tokens through `IncrementalModel::push` and report tokens/s, mean
//! and p99 latency per token. Also the plain-Rust LSTM's allocation-free
//! `step`, the path the plugin would use.
//!
//!   cargo run --release --example core_latency -- CHECKPOINT... [--tokens N]
//!
//! Single-threaded timing is what matters in a plugin; run on an idle machine.

use sp_midi::nn::lstm_cpu::LstmCpu;
use sp_midi::nn::{load_incremental, Core};
use std::path::PathBuf;
use std::time::Instant;

fn report(label: &str, mut times: Vec<f64>) {
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let p99 = times[(times.len() * 99 / 100).min(times.len() - 1)];
    println!(
        "{label:40} {:>8.0} tok/s  mean {:>7.1} µs  p99 {:>7.1} µs",
        1e6 / mean,
        mean,
        p99
    );
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let count = args
        .iter()
        .position(|a| a == "--tokens")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000usize);
    let checkpoints: Vec<PathBuf> = args
        .iter()
        .take_while(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .collect();
    // A fixed, plausible token stream: cycle through the vocabulary's notes.
    let tokens: Vec<usize> = (0..count).map(|i| 4 + (i * 7) % 160).collect();

    for checkpoint in &checkpoints {
        let (mut model, config) = load_incremental(checkpoint)?;
        let label = format!(
            "{:?} {}x{}L {}",
            config.core,
            config.embedding_degree,
            config.num_layers,
            checkpoint.file_name().unwrap().to_string_lossy()
        );
        model.reset();
        let mut times = Vec::with_capacity(count);
        for &t in &tokens {
            let started = Instant::now();
            std::hint::black_box(model.push(t)?);
            times.push(started.elapsed().as_secs_f64() * 1e6);
        }
        report(&label, times);

        if config.core == Core::Lstm {
            let mut cpu = LstmCpu::load(checkpoint)?;
            let mut times = Vec::with_capacity(count);
            for &t in &tokens {
                let started = Instant::now();
                std::hint::black_box(cpu.step(t));
                times.push(started.elapsed().as_secs_f64() * 1e6);
            }
            report(&format!("{label} (step, no alloc)"), times);
        }
    }
    Ok(())
}
