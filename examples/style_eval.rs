//! Does the model carry on in the style of music it is given?
//!
//!   cargo run --release --example style_eval -- CHECKPOINT VAL_DIR
//!     [--streams 96] [--bars 8] [--skip 4] [--seeds 2]
//!     [--temperature 0.9] [--penalty 1.0] [--top-k 40] [--top-p 0.92]
//!     [--rows none,note,p1,p2,p4,p8,p8-long,p8-anchor]
//!
//! For each held-out stream, the first `--skip` bars after its first note are
//! passed over, the next P bars are the input and the `--bars` bars after them
//! are the real continuation. The model is given the input and plays `--bars`
//! bars. Its output is compared with the real continuation of the same song
//! and with those of every other song in the set, on four features: which
//! pitches (drums) are played, where onsets fall on a 16-step bar, notes per
//! bar, and velocity. Each is a distance in 0-1.
//!
//! `auc` is the share of other songs that the output is further from than from
//! its own song: 0.5 means no sign of the input's style, 1.0 means always
//! closer to its own song. `own` is the mean distance to its own song.
//!
//! Generation copies the plugin: chunks of 64 tokens, each started from a fresh
//! model state with a replayed context, the plugin's sampler and grammar, and
//! `<EOS>` restarting from `<BOS>`. Rows:
//!
//! - `none`: no input, `<BOS>` only.
//! - `note`: the plugin's MIDI trigger, the last input note as a seed.
//! - `pN`: N bars of input, then the plugin's replay of the last
//!   `num_tokens` tokens (the model's training context) for each chunk.
//! - `pN-long`: the same, replaying the last 512 tokens.
//! - `pN-anchor`: every chunk replays the whole input, then the last
//!   `num_tokens` generated tokens.
//! - `prev`: no model; the real N previous bars stand in for the output, with
//!   N = `--bars`. `last2`: the real last 2 bars of input, looped.

use rand::rngs::StdRng;
use rand::SeedableRng;
use sp_midi::codec::{notes_from_events, Codec, MusicEvent, MusicEventKind};
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::midi::Note;
use sp_midi::nn::{load_incremental, IncrementalModel};
use sp_midi::runtime::{sample_next_token_shaped, SamplingOptions};
use sp_midi::tokens::{BOS_ID, EOS_ID, NOTE_ID_START, VELOCITY_ID_START, VOCAB_SIZE};
use std::path::PathBuf;

const BAR: u32 = 384;
const CHUNK: usize = 64;
const LONG: usize = 512;

fn value<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// One song: input and real continuation, both starting at tick 0.
struct Case {
    /// Notes of the input region, the longest prompt.
    input: Vec<Note>,
    real: Vec<Note>,
}

/// Notes in `[from, to)`, moved to start at 0.
fn window(notes: &[Note], from: u32, to: u32) -> Vec<Note> {
    notes
        .iter()
        .filter(|n| n.onset >= from && n.onset < to)
        .map(|n| Note {
            onset: n.onset - from,
            ..*n
        })
        .collect()
}

/// Tokens for `notes` ending exactly at `end`, with no `<EOS>`, so the model
/// continues from the bar line. A sentinel note at `end` makes the encoder
/// write the last time step; its own tokens are dropped.
fn prompt_tokens(codec: &dyn Codec, notes: &[Note], end: u32) -> Vec<usize> {
    let mut with_end: Vec<Note> = notes.to_vec();
    with_end.push(Note {
        onset: end,
        pitch: 0,
        duration: 12,
        velocity: 64,
    });
    let tokens = codec.encode(&with_end);
    let sentinel = tokens
        .iter()
        .rposition(|&t| t == NOTE_ID_START)
        .expect("sentinel note");
    tokens[..sentinel].to_vec()
}

/// Events of `tokens` and the tick they end at.
fn decode(codec: &dyn Codec, tokens: &[usize]) -> (Vec<MusicEvent>, u64) {
    let mut decoder = codec.stream_decoder();
    let mut events = Vec::new();
    for &t in tokens {
        decoder.push(t, &mut events);
    }
    (events, decoder.tick())
}

#[derive(Clone, Copy)]
enum Memory {
    /// The plugin: replay the last `n` tokens.
    Replay(usize),
    /// Replay the input, then the last `n` generated tokens.
    Anchor(usize),
}

struct Generator<'a> {
    model: &'a mut dyn IncrementalModel,
    codec: &'a dyn Codec,
    options: SamplingOptions,
    eos: usize,
}

impl Generator<'_> {
    /// Play `bars` bars after `prompt`, the way the plugin does. Durations are
    /// quantised, so the prompt can end a few ticks off the bar line at
    /// `bar_line`; the output is timed from the bar line.
    fn play(
        &mut self,
        rng: &mut StdRng,
        prompt: &[usize],
        bar_line: u64,
        memory: Memory,
        bars: u32,
    ) -> anyhow::Result<Vec<Note>> {
        let ends = decode(self.codec, prompt).1;
        let shaping = DensityShaping::new(0.0, DensityMode::Cap).opening_with_note();
        let mut history: Vec<usize> = prompt.to_vec();
        let mut generated: Vec<usize> = Vec::new();
        let mut decoder = self.codec.stream_decoder();
        // A decoder only reads notes after <BOS>.
        decoder.push(BOS_ID, &mut Vec::new());
        // Ticks are kept 1 bar ahead so a prompt ending early stays positive.
        let mut offset = (ends + u64::from(BAR)).saturating_sub(bar_line);
        let mut events: Vec<MusicEvent> = Vec::new();
        let end = u64::from((bars + 1) * BAR);
        let mut total = 0;
        while offset + decoder.tick() < end && total < 6000 {
            let context: Vec<usize> = match memory {
                Memory::Replay(n) => history[history.len().saturating_sub(n)..].to_vec(),
                Memory::Anchor(n) => {
                    let mut c = prompt.to_vec();
                    c.extend_from_slice(&generated[generated.len().saturating_sub(n)..]);
                    c
                }
            };
            self.model.reset();
            let mut counts = [0u32; VOCAB_SIZE];
            let mut logits = Vec::new();
            for &t in &context {
                counts[t] = counts[t].saturating_add(1);
                logits = self.model.push(t)?;
            }
            let mut last = *context.last().unwrap_or(&BOS_ID);
            for _ in 0..CHUNK {
                let token =
                    sample_next_token_shaped(rng, &logits, last, &counts, self.options, shaping);
                counts[token] = counts[token].saturating_add(1);
                total += 1;
                if token == EOS_ID {
                    // The plugin starts the next chunk from <BOS>, keeping time.
                    self.eos += 1;
                    offset += decoder.tick();
                    decoder = self.codec.stream_decoder();
                    decoder.push(BOS_ID, &mut Vec::new());
                    history = vec![BOS_ID];
                    generated.clear();
                    break;
                }
                let mut out = Vec::new();
                decoder.push(token, &mut out);
                events.extend(out.into_iter().map(|e| MusicEvent {
                    tick: e.tick + offset,
                    ..e
                }));
                history.push(token);
                generated.push(token);
                last = token;
                logits = self.model.push(token)?;
                if offset + decoder.tick() >= end {
                    break;
                }
            }
        }
        events.retain(|e| !matches!(e.kind, MusicEventKind::Restart));
        Ok(window(&notes_from_events(&events), BAR, (bars + 1) * BAR))
    }
}

/// The four features of a stretch of `bars` bars.
struct Features {
    pitch: Vec<f64>,
    slot: Vec<f64>,
    density: f64,
    velocity: Vec<f64>,
}

fn features(notes: &[Note], bars: u32) -> Features {
    let mut pitch = vec![0.0; 128];
    let mut slot = vec![0.0; 16];
    let mut velocity = vec![0.0; 8];
    for n in notes {
        pitch[usize::from(n.pitch)] += 1.0;
        slot[((n.onset % BAR) / 24) as usize] += 1.0;
        velocity[sp_midi::tokens::quantize_velocity(n.velocity)] += 1.0;
    }
    let total = notes.len().max(1) as f64;
    for v in [&mut pitch, &mut slot, &mut velocity] {
        v.iter_mut().for_each(|x| *x /= total);
    }
    Features {
        pitch,
        slot,
        density: notes.len() as f64 / f64::from(bars),
        velocity,
    }
}

fn tv(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / 2.0
}

/// Distances: pitch, slot, density, velocity, and their mean.
fn distance(a: &Features, b: &Features) -> [f64; 5] {
    let d = [
        tv(&a.pitch, &b.pitch),
        tv(&a.slot, &b.slot),
        ((a.density + 1.0) / (b.density + 1.0)).ln().abs().min(1.0),
        tv(&a.velocity, &b.velocity),
    ];
    [d[0], d[1], d[2], d[3], d.iter().sum::<f64>() / 4.0]
}

/// Mean AUC for each distance, and the mean distance to the song's own
/// continuation.
fn score(outputs: &[Features], reals: &[Features]) -> ([f64; 5], f64) {
    let mut auc = [0.0; 5];
    let mut own = 0.0;
    for (i, out) in outputs.iter().enumerate() {
        let mine = distance(out, &reals[i]);
        own += mine[4];
        let mut wins = [0.0; 5];
        for (j, real) in reals.iter().enumerate().filter(|(j, _)| *j != i) {
            let other = distance(out, real);
            for k in 0..5 {
                wins[k] += if mine[k] < other[k] {
                    1.0
                } else if mine[k] == other[k] {
                    0.5
                } else {
                    0.0
                };
                let _ = j;
            }
        }
        for k in 0..5 {
            auc[k] += wins[k] / (reals.len() - 1) as f64;
        }
    }
    let n = outputs.len() as f64;
    (auc.map(|a| a / n), own / n)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let checkpoint = PathBuf::from(&args[0]);
    let val_dir = PathBuf::from(&args[1]);
    let streams: usize = value(&args, "--streams", 96);
    let bars: u32 = value(&args, "--bars", 8);
    let skip: u32 = value(&args, "--skip", 4);
    let seeds: u64 = value(&args, "--seeds", 2);
    let options = SamplingOptions {
        temperature: value(&args, "--temperature", 0.9),
        top_k: value(&args, "--top-k", 40),
        top_p: value(&args, "--top-p", 0.92),
        repetition_penalty: value(&args, "--penalty", 1.0),
    };
    let rows: Vec<String> = value(
        &args,
        "--rows",
        "prev,last2,none,note,p1,p2,p4,p8,p8-long,p8-anchor".to_string(),
    )
    .split(',')
    .map(str::to_string)
    .collect();

    let (mut model, config) = load_incremental(&checkpoint)?;
    let codec = config.codec()?;
    let longest = 8u32.max(bars);

    // Songs with notes all through the input and the continuation.
    let mut files: Vec<PathBuf> = std::fs::read_dir(&val_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tok"))
        .collect();
    files.sort();
    let mut cases = Vec::new();
    for path in files {
        if cases.len() == streams {
            break;
        }
        let tokens = codec
            .parse(&std::fs::read_to_string(&path)?)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let notes = codec.decode(&tokens);
        let Some(first) = notes.iter().map(|n| n.onset).min() else {
            continue;
        };
        let start = (first / BAR + skip) * BAR;
        let split = start + longest * BAR;
        let input = window(&notes, start, split);
        let real = window(&notes, split, split + bars * BAR);
        let busy = |ns: &[Note], n: u32| (0..n).all(|bar| ns.iter().any(|x| x.onset / BAR == bar));
        if busy(&input, longest) && busy(&real, bars) {
            cases.push(Case { input, real });
        }
    }
    // The prompt encoding must give back the input notes.
    for case in &cases {
        let tokens = prompt_tokens(codec.as_ref(), &case.input, longest * BAR);
        let back = notes_from_events(&decode(codec.as_ref(), &tokens).0);
        anyhow::ensure!(
            back.len() == case.input.len()
                && back
                    .iter()
                    .zip(&case.input)
                    .all(|(a, b)| a.onset == b.onset && a.pitch == b.pitch),
            "prompt encoding does not round-trip"
        );
    }
    let reals: Vec<Features> = cases.iter().map(|c| features(&c.real, bars)).collect();
    let density: f64 = reals.iter().map(|f| f.density).sum::<f64>() / reals.len() as f64;
    println!(
        "{} songs, {bars} bars after {longest} bars of input, {density:.1} notes per bar; \
         {} (context {}), temperature {}, penalty {}, top-k {}, top-p {}",
        cases.len(),
        checkpoint.display(),
        config.num_tokens,
        options.temperature,
        options.repetition_penalty,
        options.top_k,
        options.top_p,
    );
    println!(
        "{:10} | {:>5} {:>5} {:>5} {:>5} {:>5} | {:>5} | {:>6} | {:>4}",
        "row", "auc", "pitch", "slot", "dens", "vel", "own", "n/bar", "eos"
    );

    for row in &rows {
        let mut runs: Vec<([f64; 5], f64, f64, usize)> = Vec::new();
        let model_row = !matches!(row.as_str(), "prev" | "last2");
        for seed in 1..=(if model_row { seeds } else { 1 }) {
            let mut outputs = Vec::new();
            let mut eos = 0;
            for (index, case) in cases.iter().enumerate() {
                let notes = match row.as_str() {
                    "prev" => window(&case.input, (longest - bars) * BAR, longest * BAR),
                    "last2" => {
                        let tail = window(&case.input, (longest - 2) * BAR, longest * BAR);
                        (0..bars / 2)
                            .flat_map(|k| {
                                tail.iter().map(move |n| Note {
                                    onset: n.onset + k * 2 * BAR,
                                    ..*n
                                })
                            })
                            .collect()
                    }
                    _ => {
                        let (prompt, bar_line, memory) = match row.as_str() {
                            "none" => (vec![BOS_ID], 0, Memory::Replay(config.num_tokens)),
                            "note" => {
                                let last = case.input.last().expect("busy input");
                                let v = last.velocity;
                                let mut p = vec![
                                    BOS_ID,
                                    NOTE_ID_START + usize::from(last.pitch),
                                    VELOCITY_ID_START + sp_midi::tokens::quantize_velocity(v),
                                ];
                                // The plugin picks the duration from velocity.
                                let index = 1 + (usize::from(v) * 10) / 127;
                                p.push(sp_midi::tokens::DURATION_ID_START + index);
                                let ends = decode(codec.as_ref(), &p).1;
                                (p, ends, Memory::Replay(config.num_tokens))
                            }
                            other => {
                                let (p, kind) = other[1..]
                                    .split_once('-')
                                    .map_or((&other[1..], ""), |(a, b)| (a, b));
                                let p: u32 = p.parse()?;
                                let notes = window(&case.input, (longest - p) * BAR, longest * BAR);
                                let tokens = prompt_tokens(codec.as_ref(), &notes, p * BAR);
                                let memory = match kind {
                                    "long" => Memory::Replay(LONG),
                                    "anchor" => Memory::Anchor(config.num_tokens),
                                    _ => Memory::Replay(config.num_tokens),
                                };
                                (tokens, u64::from(p * BAR), memory)
                            }
                        };
                        let mut generator = Generator {
                            model: model.as_mut(),
                            codec: codec.as_ref(),
                            options,
                            eos: 0,
                        };
                        let mut rng = StdRng::seed_from_u64(seed * 1000 + index as u64);
                        let notes = generator.play(&mut rng, &prompt, bar_line, memory, bars)?;
                        eos += generator.eos;
                        notes
                    }
                };
                outputs.push(features(&notes, bars));
            }
            let (auc, own) = score(&outputs, &reals);
            let dens = outputs.iter().map(|f| f.density).sum::<f64>() / outputs.len() as f64;
            runs.push((auc, own, dens, eos));
        }
        let n = runs.len() as f64;
        let mean =
            |f: &dyn Fn(&([f64; 5], f64, f64, usize)) -> f64| runs.iter().map(f).sum::<f64>() / n;
        let spread = if runs.len() > 1 {
            format!(
                " (seeds {})",
                runs.iter()
                    .map(|r| format!("{:.3}", r.0[4]))
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        } else {
            String::new()
        };
        println!(
            "{row:10} | {:>5.3} {:>5.3} {:>5.3} {:>5.3} {:>5.3} | {:>5.3} | {:>6.1} | {:>4}{spread}",
            mean(&|r| r.0[4]),
            mean(&|r| r.0[0]),
            mean(&|r| r.0[1]),
            mean(&|r| r.0[2]),
            mean(&|r| r.0[3]),
            mean(&|r| r.1),
            mean(&|r| r.2),
            runs.iter().map(|r| r.3).sum::<usize>(),
        );
    }
    Ok(())
}
