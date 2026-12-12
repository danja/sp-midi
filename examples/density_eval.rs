//! Compare density controls on a trained event-format drum model:
//! sampling-time tilt, length cap, both, and the rule-based infill applied
//! after generation.
//!
//!   cargo run --release --example density_eval -- CHECKPOINT [--samples N] [--count T]
//!     [--sparser] [--no-infill] [--plugin-sampling]
//!
//! `--sparser` tries densities below 0 instead of above, `--no-infill` leaves
//! out the rule-based infill.
//!
//! For each setting: notes per active bar, empty-bar share, 16th-grid share,
//! polyphony, bar repetition (lag 1 / 4), and the mean log-probability per
//! token that the *unshaped* model assigns to what was generated (how far
//! shaping pushes it from its own distribution; n/a for infill).

use rand::rngs::StdRng;
use rand::SeedableRng;
use sp_midi::codec::{notes_from_events, MusicEvent, MusicEventKind, BOS_ID};
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::infill::Infill;
use sp_midi::metrics;
use sp_midi::midi::Note;
use sp_midi::nn::{generate_shaped, load_incremental};
use sp_midi::runtime::SamplingOptions;
use std::path::PathBuf;

fn arg(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Density levels to try: `--sparser` for -0.25 to -1, else 0.25 to 1.
fn levels(args: &[String]) -> Vec<f32> {
    let sign = if args.iter().any(|a| a == "--sparser") {
        -1.0
    } else {
        1.0
    };
    [0.25f32, 0.5, 0.75, 1.0].iter().map(|d| sign * d).collect()
}

fn events_of(codec: &dyn sp_midi::codec::Codec, tokens: &[usize]) -> Vec<MusicEvent> {
    let mut decoder = codec.stream_decoder();
    let mut events = Vec::new();
    for &t in tokens {
        let before = events.len();
        decoder.push(t, &mut events);
        // Stop at the first restart: metrics look at one stream.
        if events[before..]
            .iter()
            .any(|e| matches!(e.kind, MusicEventKind::Restart))
        {
            events.truncate(before);
            break;
        }
    }
    events
}

fn report(label: &str, streams: &[Vec<Note>], log_prob: Option<f64>) {
    let m = metrics::compute(streams);
    println!(
        "{label:14} | {:>6.1} {:>5.2} {:>5.2} {:>5.2} {:>5.2} {:>5.2} | {:>8}",
        m.notes_per_active_bar,
        m.empty_bar_share,
        m.grid16_share,
        m.polyphony,
        m.repeat_1,
        m.repeat_4,
        log_prob.map_or("n/a".to_string(), |lp| format!("{lp:.3}")),
    );
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let checkpoint = PathBuf::from(&args[0]);
    let samples = arg(&args, "--samples", 16);
    let count = arg(&args, "--count", 896);
    let (mut model, config) = load_incremental(&checkpoint)?;
    let codec = config.codec()?;
    // `--plugin-sampling`: the plugin's defaults instead of the drum setting.
    let plugin = args.iter().any(|a| a == "--plugin-sampling");
    let options = SamplingOptions {
        temperature: if plugin { 0.9 } else { 0.8 },
        top_k: 40,
        top_p: 0.92,
        repetition_penalty: if plugin { 1.08 } else { 1.0 },
    };

    println!(
        "{:14} | {:>6} {:>5} {:>5} {:>5} {:>5} {:>5} | {:>8}",
        "setting", "n/abar", "empty", "grid", "poly", "rep1", "rep4", "logp/tok"
    );
    let mut base_events: Vec<Vec<MusicEvent>> = Vec::new();
    let settings: Vec<(String, f32, Option<DensityMode>)> =
        std::iter::once(("off".to_string(), 0.0, None))
            .chain(levels(&args).into_iter().flat_map(|d| {
                [DensityMode::Tilt, DensityMode::Cap, DensityMode::Both]
                    .into_iter()
                    .map(move |mode| (format!("{mode:?} {d:+.2}").to_lowercase(), d, Some(mode)))
            }))
            .collect();
    for (label, density, mode) in settings {
        let shaping = mode.map_or(DensityShaping::OFF, |m| DensityShaping::new(density, m));
        let mut streams = Vec::new();
        let mut log_prob = 0.0;
        for seed in 1..=samples as u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let generated = generate_shaped(
                model.as_mut(),
                codec.as_ref(),
                &mut rng,
                &[BOS_ID],
                count,
                options,
                shaping,
            )?;
            log_prob += generated.mean_log_prob;
            let events = events_of(codec.as_ref(), &generated.tokens);
            streams.push(notes_from_events(&events));
            if mode.is_none() {
                base_events.push(events);
            }
        }
        report(&label, &streams, Some(log_prob / samples as f64));
    }
    for strength in [0.25f32, 0.5, 0.75, 1.0]
        .into_iter()
        .filter(|_| !args.iter().any(|a| a == "--no-infill"))
    {
        let streams: Vec<Vec<Note>> = base_events
            .iter()
            .map(|events| {
                let mut infill = Infill::new(strength);
                infill.set_drums(true);
                let mut out = Vec::new();
                infill.process(events, 0, &mut out);
                notes_from_events(&out)
            })
            .collect();
        report(&format!("infill {strength:.2}"), &streams, None);
    }
    Ok(())
}
