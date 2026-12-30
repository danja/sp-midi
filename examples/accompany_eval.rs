//! How well accompanists fit held-out songs, played through `parts::Band` the way
//! the plugin does it.
//!
//!   cargo run --release --example accompany_eval -- data/parts/val \
//!     [CHECKPOINT...] [--songs N] [--temperature T] [--density D] [--lstm]
//!
//! --lstm leaves out the rules with the transformer, which take far longer.
//!
//! One part of a song is the input, and the output is compared with the song's own
//! other parts over 8 bars. "live" plays 16 bars of input and scores the last 8,
//! hearing it 0.35 s late at 120 BPM. "loop" plays the same 8 bars twice and
//! scores the second time.
//!
//! * fit: share of the output (by note length) whose pitch class the real parts
//!   also play in that half bar.
//! * AUC: share of other songs whose real parts are less like the output than
//!   this song's, by pitch classes per half bar. 0.5 is chance.
//! * clash: share of the output a semitone away from an input note sounding with it.
//! * empty: share of bars in which a made-up part plays nothing, over its parts.
//! * bass, chords, melody: notes a bar, and for chords the notes struck together.
//!
//! Rows: "real" is the song's own parts, "other" those of another song, "rules" is
//! `HarmonyFollow` on the plugin's melodic LSTM and transformer, then each
//! checkpoint. The first lines time the rules on one thread.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use sp_midi::codec::{Codec, CodecSpec, FramesCodec};
use sp_midi::follow::{InputHistory, BAR};
use sp_midi::midi::Note;
use sp_midi::nn::embedded::EmbeddedModel;
use sp_midi::parts::accompany::{Accompanist, Band, Style};
use sp_midi::parts::harmony::HarmonyFollow;
use sp_midi::parts::mode::{InputMode, Live, Loop};
use sp_midi::parts::model::ModelAccompanist;
use sp_midi::parts::{Role, RoleNote, RoleSet, Score};
use sp_midi::runtime::SamplingOptions;
use std::path::{Path, PathBuf};
use std::time::Instant;

const LSTM: &[u8] = include_bytes!("../plugin/sp-midi-vst3/assets/melodic-lstm.safetensors");
const LSTM_CONFIG: &str = include_str!("../plugin/sp-midi-vst3/assets/melodic-lstm.json");

const TRANSFORMER: &[u8] =
    include_bytes!("../plugin/sp-midi-vst3/assets/melodic-transformer.safetensors");
const TRANSFORMER_CONFIG: &str =
    include_str!("../plugin/sp-midi-vst3/assets/melodic-transformer.json");
/// The melodic models the rules can use.
const RULES: [(&str, &[u8], &str); 2] = [
    ("rules, LSTM", LSTM, LSTM_CONFIG),
    ("rules, transformer", TRANSFORMER, TRANSFORMER_CONFIG),
];

fn rules(weights: &'static [u8], config: &'static str) -> Box<dyn Accompanist> {
    let load = move || EmbeddedModel::from_bytes(weights, config);
    Box::new(HarmonyFollow::new(Box::new(load)))
}

const BARS: u32 = 8;
const LOOKAHEAD: u64 = 67;
const HALF: u32 = BAR as u32 / 2;

fn songs(val: &Path, limit: usize) -> anyhow::Result<Vec<Score>> {
    // Between them these two hold every part of each song as output.
    let dirs = ["loop-melody", "loop-bass"].map(|name| val.join(name));
    let codec = FramesCodec::new(match CodecSpec::for_tokens_dir(&dirs[0])? {
        CodecSpec::Frames(spec) => spec,
        _ => anyhow::bail!("not a frames directory"),
    })?;
    let read = |path: PathBuf| -> anyhow::Result<Score> {
        let text = std::fs::read_to_string(path)?;
        Ok(codec.decode_score(&codec.parse(&text).map_err(anyhow::Error::msg)?))
    };
    let mut names: Vec<_> = std::fs::read_dir(&dirs[0])?
        .map(|entry| Ok(entry?.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    names.retain(|name| name.to_string_lossy().ends_with(".tok"));
    names.sort();
    let mut songs = Vec::new();
    for name in names {
        let bass_and_chords = read(dirs[0].join(&name))?;
        let melody = read(dirs[1].join(&name))?.only(RoleSet::of([Role::Melody]));
        let all = [bass_and_chords.notes(), melody.notes()].concat();
        let song = Score::new(all).slice(0, 2 * BARS * BAR as u32);
        // Every part has to play in the bars that are scored.
        let scored = song.slice(BARS * BAR as u32, 2 * BARS * BAR as u32);
        let busy = |role| scored.part(role).len() >= 8;
        if Role::ALL.into_iter().all(busy) {
            songs.push(song);
        }
        if songs.len() == limit {
            break;
        }
    }
    Ok(songs)
}

/// Seconds-weighted pitch classes in each half bar.
fn chroma(score: &Score) -> Vec<[f32; 12]> {
    let mut halves = vec![[0.0; 12]; 2 * BARS as usize];
    for n in score.notes() {
        let end = n.note.onset + n.note.duration.min(BAR as u32);
        let mut at = n.note.onset;
        while at < end {
            let half = (at / HALF) as usize;
            let next = ((half as u32 + 1) * HALF).min(end);
            if let Some(half) = halves.get_mut(half) {
                half[usize::from(n.note.pitch % 12)] += (next - at) as f32;
            }
            at = next;
        }
    }
    halves
}

fn likeness(a: &[[f32; 12]], b: &[[f32; 12]]) -> f32 {
    let dot = |x: &[f32; 12], y: &[f32; 12]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    let of = |(a, b): (&[f32; 12], &[f32; 12])| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1.0);
    a.iter().zip(b).map(of).sum::<f32>() / a.len() as f32
}

fn fit(output: &[[f32; 12]], real: &[[f32; 12]]) -> f32 {
    let (mut fits, mut all) = (0.0, 0.0);
    for (output, real) in output.iter().zip(real) {
        for (o, r) in output.iter().zip(real) {
            all += o;
            // Shorter than a 16th is a passing note.
            fits += if *r >= 24.0 { *o } else { 0.0 };
        }
    }
    fits / f32::max(all, 1.0)
}

fn clash(output: &Score, input: &Score) -> f32 {
    let end = |n: &Note| n.onset + n.duration;
    let (mut clashing, mut together) = (0.0, 0.0);
    for o in output.notes() {
        for i in input.notes() {
            let both =
                end(&o.note).min(end(&i.note)) as f32 - o.note.onset.max(i.note.onset) as f32;
            if both > 0.0 {
                together += both;
                let apart = (i32::from(o.note.pitch) - i32::from(i.note.pitch)).rem_euclid(12);
                clashing += if apart == 1 || apart == 11 { both } else { 0.0 };
            }
        }
    }
    clashing / f32::max(together, 1.0)
}

fn empty(output: &Score, wanted: RoleSet) -> f32 {
    let (mut empty, mut all) = (0, 0);
    for role in wanted.iter() {
        let mut plays = [false; BARS as usize];
        for note in output.part(role) {
            if let Some(bar) = plays.get_mut((note.onset / BAR as u32) as usize) {
                *bar = true;
            }
        }
        empty += plays.iter().filter(|plays| !**plays).count();
        all += plays.len();
    }
    empty as f32 / all.max(1) as f32
}

fn play(
    accompanist: Box<dyn Accompanist>,
    mode: Box<dyn InputMode>,
    input: &Score,
    given: RoleSet,
    seed: u64,
    (temperature, density): (f32, f32),
) -> anyhow::Result<(Score, Vec<f64>)> {
    let mut band = Band::new(accompanist, mode, given, RoleSet::of(Role::ALL));
    let mut history = InputHistory::new();
    // The keys going down and up, in the order the plugin would hear them.
    let mut keys: Vec<(u64, bool, Note)> = Vec::new();
    for n in input.notes() {
        let start = u64::from(n.note.onset);
        keys.push((start, true, n.note));
        keys.push((start + u64::from(n.note.duration), false, n.note));
    }
    keys.sort_by_key(|(tick, on, _)| (*tick, *on));
    let mut keys = keys.into_iter().peekable();
    let style = Style {
        sampling: SamplingOptions {
            temperature,
            top_k: 40,
            top_p: 0.92,
            repetition_penalty: 1.0,
        },
        density,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut notes = Vec::new();
    let mut times = Vec::new();
    while band.tick() < 2 * u64::from(BARS) * BAR {
        let heard = band.tick().saturating_sub(LOOKAHEAD);
        while let Some((tick, on, note)) = keys.next_if(|key| key.0 <= heard) {
            if on {
                history.note_on(tick, note.pitch, note.velocity);
            } else {
                history.note_off(tick, note.pitch);
            }
        }
        let started = Instant::now();
        let made = band.next(&history, heard, LOOKAHEAD, style, &mut rng)?;
        times.push(started.elapsed().as_secs_f64() * 1000.0);
        for timed in made {
            let mut note: RoleNote = timed.note;
            note.note.onset = timed.tick as u32;
            notes.push(note);
        }
    }
    Ok((Score::new(notes), times))
}

fn main() -> anyhow::Result<()> {
    let (mut limit, mut temperature, mut density, mut rows) = (200, 0.9, 0.0, RULES.len());
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--songs" => limit = args.next().unwrap_or_default().parse()?,
            "--temperature" => temperature = args.next().unwrap_or_default().parse()?,
            "--density" => density = args.next().unwrap_or_default().parse()?,
            "--lstm" => rows = 1,
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    anyhow::ensure!(!paths.is_empty(), "give the val directory");
    let songs = songs(&paths[0], limit)?;
    println!(
        "{} songs, temperature {temperature}, density {density}",
        songs.len()
    );
    let given = RoleSet::of([Role::Melody]);
    for (name, weights, config) in RULES.into_iter().take(rows) {
        let mut times = Vec::new();
        for song in songs.iter().take(2) {
            let band = rules(weights, config);
            let input = song.only(given);
            times.extend(
                play(
                    band,
                    Box::new(Live),
                    &input,
                    given,
                    0,
                    (temperature, density),
                )?
                .1,
            );
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{name}: half a beat of bass and chords takes {:.1} ms, 99% under {:.1}, slowest {:.1}",
            times.iter().sum::<f64>() / times.len() as f64,
            times[times.len() * 99 / 100],
            times[times.len() - 1]
        );
    }
    let mut models = Vec::new();
    for path in &paths[1..] {
        let config = std::fs::read_to_string(path.with_extension("json"))?;
        models.push((std::fs::read(path)?, config));
    }
    let second = |score: &Score| score.slice(BARS * BAR as u32, 2 * BARS * BAR as u32);
    let looped = |score: &Score| {
        let half = second(score);
        let again = half.notes().iter().map(|n| {
            let mut n = *n;
            n.note.onset += BARS * BAR as u32;
            n
        });
        Score::new(half.notes().iter().copied().chain(again).collect())
    };
    println!(
        "{:5} {:7} {:24} {:>5} {:>5} {:>6} {:>6} {:>5} {:>6} {:>6} {:>5}",
        "mode",
        "input",
        "accompanist",
        "fit",
        "AUC",
        "clash",
        "empty",
        "bass",
        "chords",
        "melody",
        "voice"
    );
    for mode in ["live", "loop"] {
        for role in [Role::Melody, Role::Bass, Role::Chords] {
            let given = RoleSet::of([role]);
            let wanted = RoleSet::of(Role::ALL.into_iter().filter(|r| *r != role));
            let real: Vec<Score> = songs.iter().map(|s| second(s).only(wanted)).collect();
            let real_chroma: Vec<_> = real.iter().map(chroma).collect();
            let inputs: Vec<Score> = songs.iter().map(|s| second(s).only(given)).collect();
            let show = |name: &str, outputs: &[Score]| {
                let count = outputs.len() as f32;
                let mean =
                    |f: &dyn Fn(usize) -> f32| (0..outputs.len()).map(f).sum::<f32>() / count;
                let chromas: Vec<_> = outputs.iter().map(chroma).collect();
                let auc = mean(&|i| {
                    let own = likeness(&chromas[i], &real_chroma[i]);
                    let less = (0..songs.len()).filter(|&j| j != i).map(|j| {
                        let other = likeness(&chromas[i], &real_chroma[j]);
                        f32::from(u8::from(other < own)) + 0.5 * f32::from(u8::from(other == own))
                    });
                    less.sum::<f32>() / (songs.len() - 1) as f32
                });
                let per_bar = |role| mean(&|i| outputs[i].part(role).len() as f32) / BARS as f32;
                let voices = {
                    let (mut notes, mut onsets) = (0, 0);
                    for output in outputs {
                        let mut at: Vec<u32> =
                            output.part(Role::Chords).iter().map(|n| n.onset).collect();
                        notes += at.len();
                        at.dedup();
                        onsets += at.len();
                    }
                    notes as f32 / onsets.max(1) as f32
                };
                println!(
                    "{mode:5} {:7} {name:24} {:5.2} {auc:5.2} {:5.1}% {:5.1}% {:5.1} {:6.1} {:6.1} {voices:5.2}",
                    role.label(),
                    mean(&|i| fit(&chromas[i], &real_chroma[i])),
                    100.0 * mean(&|i| clash(&outputs[i], &inputs[i])),
                    100.0 * mean(&|i| empty(&outputs[i], wanted)),
                    per_bar(Role::Bass),
                    per_bar(Role::Chords),
                    per_bar(Role::Melody),
                );
            };
            show("real", &real);
            let mut other = real.clone();
            other.rotate_left(1);
            show("other", &other);
            let run = |make: &(dyn Fn() -> anyhow::Result<Box<dyn Accompanist>> + Sync)| {
                songs
                    .par_iter()
                    .enumerate()
                    .map(|(index, song)| {
                        let (input, how): (Score, Box<dyn InputMode>) = if mode == "live" {
                            (song.only(given), Box::new(Live))
                        } else {
                            (looped(&song.only(given)), Box::new(Loop { bars: BARS }))
                        };
                        let seed = index as u64;
                        let (output, _) =
                            play(make()?, how, &input, given, seed, (temperature, density))?;
                        Ok(second(&output))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            };
            for (name, weights, config) in RULES.into_iter().take(rows) {
                show(name, &run(&|| Ok(rules(weights, config)))?);
            }
            for (path, (weights, config)) in paths[1..].iter().zip(&models) {
                let trained = || -> anyhow::Result<Box<dyn Accompanist>> {
                    let model = EmbeddedModel::from_bytes(weights, config)?;
                    Ok(Box::new(ModelAccompanist::new(model)?))
                };
                let name = path.parent().and_then(|p| p.file_name());
                show(&name.unwrap_or_default().to_string_lossy(), &run(&trained)?);
            }
        }
    }
    Ok(())
}
