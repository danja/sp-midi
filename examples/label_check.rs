//! How good the melody guess in `parts::label` is: in files that name a melody
//! track, take the names away and see if the rules still pick the same
//! instrument. Bass is checked the same way, without its General MIDI program.
//!
//!   cargo run --release --example label_check -- MANIFEST

use rayon::prelude::*;
use sp_midi::parts::{label::label, source, Role};

fn main() -> anyhow::Result<()> {
    let manifest = std::env::args().nth(1).expect("a manifest");
    let paths = sp_midi::manifest::read_paths(manifest.as_ref())?;
    // (role, found with names, same without, another one, none)
    let results: Vec<[[usize; 3]; 2]> = paths
        .par_iter()
        .filter_map(|path| source::read(&std::fs::read(path).ok()?).ok())
        .map(|file| {
            let truth = label(&file);
            let mut blind = file.clone();
            for instrument in &mut blind.instruments {
                instrument.name.clear();
            }
            let guess = label(&blind);
            let named = |words: &[&str]| {
                let has = |name: &str| words.iter().any(|word| name.contains(word));
                file.instruments.iter().any(|i| has(&i.name))
            };
            let count = |role, words: &[&str]| {
                let (truth, guess) = (truth.part(role), guess.part(role));
                match () {
                    _ if truth.is_empty() || !named(words) => [0, 0, 0],
                    _ if truth == guess => [1, 0, 0],
                    _ if guess.is_empty() => [0, 0, 1],
                    _ => [0, 1, 0],
                }
            };
            [
                count(Role::Melody, &["melod", "vocal", "voice", "lead"]),
                count(Role::Bass, &["bass"]),
            ]
        })
        .collect();
    for (index, role) in ["melody", "bass"].into_iter().enumerate() {
        let sum = |i: usize| results.iter().map(|r| r[index][i]).sum::<usize>();
        let total = (sum(0) + sum(1) + sum(2)).max(1) as f64;
        println!(
            "{role}: {} files that name one; same without names {:.0}%, another {:.0}%, none {:.0}%",
            total,
            100.0 * sum(0) as f64 / total,
            100.0 * sum(1) as f64 / total,
            100.0 * sum(2) as f64 / total
        );
    }
    Ok(())
}
