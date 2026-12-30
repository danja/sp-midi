//! Pluggable tokenizers ("codecs").
//!
//! A codec owns everything that depends on the token layout: the vocabulary,
//! how notes become tokens, which token may follow which (the [`Grammar`]),
//! and how tokens become timed events again (the [`StreamDecoder`]).
//! Training, generation, metrics and the plugin only use this interface, so a
//! new representation is one new module.
//!
//! Validation and whole-sequence decoding are derived from the grammar and the
//! stream decoder, so a codec cannot disagree with itself about what is valid.

mod event;
mod frames;
mod metric;
mod performance;
mod pitch_map;
mod vocab;

pub use event::EventCodec;
pub use frames::{FramesCodec, FramesDecoder, FramesSpec, Setup};
pub use metric::{MetricCodec, MetricSpec, PositionStyle};
pub use performance::{PerformanceCodec, PerformanceSpec};
pub use pitch_map::PitchMap;
pub use vocab::Vocab;

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

use crate::midi::Note;

/// Every codec puts the specials at these IDs, so prompts and padding work
/// the same way everywhere.
pub const BOS_ID: usize = 0;
pub const EOS_ID: usize = 1;
pub const PAD_ID: usize = 2;
pub const SPECIAL_SYMBOLS: [&str; 3] = ["<BOS>", "<EOS>", "<PAD>"];

/// File written next to a token directory to record how it was encoded.
pub const CODEC_FILE: &str = "codec.json";

/// One musical action produced while streaming tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MusicEventKind {
    /// A note starts at the event tick.
    NoteOn { pitch: u8, velocity: f32 },
    /// A previously started note ends at the event tick.
    NoteOff { pitch: u8 },
    /// `<EOS>` was emitted; the stream restarts at tick zero.
    Restart,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MusicEvent {
    /// Position in normalized 96-ticks-per-quarter time.
    pub tick: u64,
    pub kind: MusicEventKind,
}

/// Which tokens may come next. Stateful, so it can enforce things like
/// "positions increase within a bar".
pub trait Grammar: Send {
    fn allowed(&self, token: usize) -> bool;
    /// Advance the state. Callers only push tokens that were allowed.
    fn push(&mut self, token: usize);
}

/// Turns tokens into timed note events as they arrive.
///
/// Every `NoteOn` is immediately followed by its `NoteOff` in the output, and
/// tokens the grammar would reject are ignored.
pub trait StreamDecoder: Send {
    fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>);
    /// The decoder's current time position.
    fn tick(&self) -> u64;
}

/// A token representation of note data.
pub trait Codec: Send + Sync {
    fn spec(&self) -> CodecSpec;
    fn vocab(&self) -> &Vocab;
    /// Encode one track's notes (normalized ticks) as `<BOS> ... <EOS>`.
    fn encode(&self, notes: &[Note]) -> Vec<usize>;
    fn grammar(&self) -> Box<dyn Grammar>;
    fn stream_decoder(&self) -> Box<dyn StreamDecoder>;

    /// Ticks `token` moves time on, for codecs with tokens that only do that.
    /// Density works on these in live playing.
    fn time_shift(&self, _token: usize) -> Option<u32> {
        None
    }

    /// Which tokens training should learn to predict, for codecs where some of a
    /// stream is input. `None` means all of them.
    fn scored(&self, _tokens: &[usize]) -> Option<Vec<bool>> {
        None
    }

    /// Strict check used on extracted streams.
    fn validate(&self, tokens: &[usize]) -> Result<(), String> {
        if tokens.first() != Some(&BOS_ID) {
            return Err("stream must start with <BOS>".into());
        }
        if tokens.last() != Some(&EOS_ID) {
            return Err("stream must end with <EOS>".into());
        }
        let mut grammar = self.grammar();
        for (index, &token) in tokens.iter().enumerate() {
            if !grammar.allowed(token) {
                return Err(format!(
                    "token {} ({}) not allowed at position {index}",
                    token,
                    self.vocab().symbol(token).unwrap_or("?")
                ));
            }
            grammar.push(token);
        }
        if tokens[1..tokens.len() - 1].contains(&EOS_ID) {
            return Err("<EOS> inside the stream".into());
        }
        Ok(())
    }

    /// Lenient decode of one stream: invalid tokens are skipped and decoding
    /// stops at the first `<EOS>` after content.
    fn decode(&self, tokens: &[usize]) -> Vec<Note> {
        let mut decoder = self.stream_decoder();
        let mut events = Vec::new();
        for &token in tokens {
            let before = events.len();
            decoder.push(token, &mut events);
            if events[before..]
                .iter()
                .any(|event| matches!(event.kind, MusicEventKind::Restart))
            {
                events.truncate(before);
                if !events.is_empty() {
                    break;
                }
            }
        }
        notes_from_events(&events)
    }

    /// Token IDs to the space-separated text stored in `.tok` files.
    fn render(&self, tokens: &[usize]) -> String {
        self.vocab().render(tokens)
    }

    /// Text from a `.tok` file to token IDs.
    fn parse(&self, text: &str) -> Result<Vec<usize>, String> {
        self.vocab().parse(text)
    }
}

/// Pair decoder events back into notes.
pub fn notes_from_events(events: &[MusicEvent]) -> Vec<Note> {
    let mut notes = Vec::new();
    let mut iter = events.iter().peekable();
    while let Some(event) = iter.next() {
        if let MusicEventKind::NoteOn { pitch, velocity } = event.kind {
            let end = match iter.peek() {
                Some(MusicEvent {
                    tick,
                    kind: MusicEventKind::NoteOff { pitch: off },
                }) if *off == pitch => {
                    iter.next();
                    *tick
                }
                _ => event.tick + 1,
            };
            notes.push(Note {
                onset: event.tick as u32,
                pitch,
                duration: end.saturating_sub(event.tick).max(1) as u32,
                velocity: (velocity * 127.0).round().clamp(1.0, 127.0) as u8,
            });
        }
    }
    notes
}

/// Serializable description of a codec; stored in checkpoints and next to
/// token directories.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CodecSpec {
    /// The v3 event format: `[S] N V D` notes and `R D` rests.
    Event {
        /// Encode note lengths as time-to-next-onset (drum style).
        #[serde(default)]
        drum_lengths: bool,
    },
    /// Bar and position tokens on a metric grid.
    Metric(MetricSpec),
    /// Time shifts and overlapping notes, for played music.
    Performance(PerformanceSpec),
    /// Several parts, some given and the others made up to go with them.
    Frames(FramesSpec),
}

impl Default for CodecSpec {
    fn default() -> Self {
        Self::Event {
            drum_lengths: false,
        }
    }
}

impl CodecSpec {
    pub fn build(&self) -> anyhow::Result<Box<dyn Codec>> {
        Ok(match self {
            Self::Event { drum_lengths } => Box::new(EventCodec::new(*drum_lengths)),
            Self::Metric(spec) => Box::new(MetricCodec::new(spec.clone())?),
            Self::Performance(spec) => Box::new(PerformanceCodec::new(spec.clone())?),
            Self::Frames(spec) => Box::new(FramesCodec::new(spec.clone())?),
        })
    }

    /// Version of the token layout; checkpoints record it.
    pub fn vocab_version(&self) -> u32 {
        match self {
            Self::Event { .. } => 3,
            Self::Metric(_) => metric::VERSION,
            Self::Performance(_) => performance::VERSION,
            Self::Frames(_) => frames::VERSION,
        }
    }

    /// Whether models trained on `self` can read tokens written by `other`.
    /// Encoding-only options (like drum note lengths) don't change the layout.
    pub fn same_layout(&self, other: &CodecSpec) -> bool {
        match (self, other) {
            (Self::Event { .. }, Self::Event { .. }) => true,
            (Self::Metric(a), Self::Metric(b)) => a == b,
            (Self::Performance(a), Self::Performance(b)) => a == b,
            (Self::Frames(a), Self::Frames(b)) => a == b,
            _ => false,
        }
    }

    /// Read `codec.json` from a token directory; directories without one were
    /// written before codecs existed and use the event codec.
    pub fn for_tokens_dir(dir: &Path) -> anyhow::Result<CodecSpec> {
        let path = dir.join(CODEC_FILE);
        if !path.is_file() {
            return Ok(CodecSpec::default());
        }
        Self::from_json_file(&path)
    }

    /// Read a codec from `codec.json` or from a checkpoint's config sidecar.
    pub fn from_json_file(path: &Path) -> anyhow::Result<CodecSpec> {
        use anyhow::Context;
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        if let Ok(spec) = serde_json::from_str::<CodecSpec>(&text) {
            return Ok(spec);
        }
        let config: crate::model::ModelConfig = serde_json::from_str(&text)
            .with_context(|| format!("{} is neither a codec nor a model config", path.display()))?;
        Ok(config.codec)
    }

    pub fn write_to_dir(&self, dir: &Path) -> anyhow::Result<()> {
        fs::create_dir_all(dir)?;
        fs::write(dir.join(CODEC_FILE), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Sample-free helper: does a whole sequence obey the grammar from the start?
pub fn obeys_grammar(codec: &dyn Codec, tokens: &[usize]) -> bool {
    let mut grammar = codec.grammar();
    tokens.iter().all(|&token| {
        let ok = grammar.allowed(token);
        grammar.push(token);
        ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_json_round_trips_and_defaults() {
        let spec = CodecSpec::Metric(MetricSpec::drums());
        let json = serde_json::to_string(&spec).unwrap();
        assert_eq!(serde_json::from_str::<CodecSpec>(&json).unwrap(), spec);
        let old: CodecSpec = serde_json::from_str(r#"{"kind":"event"}"#).unwrap();
        assert_eq!(old, CodecSpec::default());
    }
}
