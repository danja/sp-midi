//! What live playing needs from a token format: a decoder, a sampler, the
//! prompt for a trigger note, and where a context may be cut.
//!
//! The plugin's worker and [`crate::session::Voice`] go through this, so they
//! can play a model in any codec. The event format keeps the sampler and
//! decoder it has always had, token for token. Other codecs use their own
//! grammar and stream decoder.

use anyhow::Result;
use rand::Rng;

use crate::codec::{Codec, CodecSpec, Grammar, MusicEvent, StreamDecoder, BOS_ID, EOS_ID};
use crate::density::DensityShaping;
use crate::follow::anchored_tail;
use crate::midi::Note;
use crate::runtime::{sample_masked, sample_next_token_shaped, SamplingOptions, StreamingDecoder};
use crate::tokens::{
    quantize_velocity, DURATION_ID_START, DURATION_TICKS, NOTE_ID_START, TICKS_PER_QUARTER,
    VELOCITY_ID_START, VOCAB_SIZE,
};

/// The most time shifts sampled in a row, so a gap stays under three of the
/// longest one: 3 s for the piano format at 120 BPM. Every long shift makes the
/// next one likelier to a piano model, and without a limit it can sit silent for
/// minutes. In the MAESTRO validation files 0.07% of gaps take four shifts or
/// more (docs/piano.md).
const MAX_SHIFTS: usize = 3;

pub struct PlayFormat {
    codec: Box<dyn Codec>,
    /// Ticks each token moves time on by itself, for codecs that have such
    /// tokens ([`Codec::time_shift`]).
    shifts: Vec<Option<u32>>,
}

impl PlayFormat {
    pub fn new(spec: &CodecSpec) -> Result<Self> {
        let codec = spec.build()?;
        let shifts = (0..codec.vocab().len())
            .map(|token| codec.time_shift(token))
            .collect();
        Ok(Self { codec, shifts })
    }

    pub fn codec(&self) -> &dyn Codec {
        self.codec.as_ref()
    }

    fn is_event(&self) -> bool {
        matches!(self.codec.spec(), CodecSpec::Event { .. })
    }

    pub fn decoder(&self) -> PlayDecoder {
        if self.is_event() {
            PlayDecoder::Event(StreamingDecoder::new())
        } else {
            PlayDecoder::Codec(self.codec.stream_decoder())
        }
    }

    /// A sampler for the tokens after `prompt`.
    pub fn sampler(
        &self,
        prompt: &[usize],
        options: SamplingOptions,
        shaping: DensityShaping,
    ) -> TokenSampler<'_> {
        let mut counts = vec![0u32; self.codec.vocab().len()];
        for &token in prompt {
            if let Some(count) = counts.get_mut(token) {
                *count = count.saturating_add(1);
            }
        }
        let grammar = (!self.is_event()).then(|| {
            let mut grammar = self.codec.grammar();
            prompt.iter().for_each(|&token| grammar.push(token));
            grammar
        });
        TokenSampler {
            format: self,
            grammar,
            counts,
            last: prompt.last().copied().unwrap_or(BOS_ID),
            shifts_in_a_row: prompt
                .iter()
                .rev()
                .take_while(|&&token| self.shift(token).is_some())
                .count(),
            options,
            shaping,
        }
    }

    fn shift(&self, token: usize) -> Option<u32> {
        self.shifts.get(token).copied().flatten()
    }

    fn longest_shift(&self) -> u32 {
        self.shifts.iter().flatten().max().copied().unwrap_or(0)
    }

    /// Whether `token` keeps the gap within [`MAX_SHIFTS`]. The last one
    /// can't be the longest, so that every gap keeps its one spelling.
    fn gap_allows(&self, shifts_in_a_row: usize, token: usize) -> bool {
        self.shift(token).is_none_or(|ticks| {
            shifts_in_a_row + 1 < MAX_SHIFTS
                || (shifts_in_a_row < MAX_SHIFTS && ticks < self.longest_shift())
        })
    }

    /// The prompt for a phrase that opens with a note played in by the host.
    pub fn seed(&self, key: u8, velocity: u8) -> Vec<usize> {
        let key = key.min(127);
        if self.is_event() {
            return vec![
                BOS_ID,
                NOTE_ID_START + usize::from(key),
                VELOCITY_ID_START + quantize_velocity(velocity),
                DURATION_ID_START + duration_index_from_velocity(velocity),
            ];
        }
        let mut tokens = self.codec.encode(&[Note {
            onset: 0,
            pitch: key,
            duration: TICKS_PER_QUARTER,
            velocity: velocity.clamp(1, 127),
        }]);
        tokens.pop(); // the <EOS>
        tokens
    }

    /// The last `n` or fewer of `generated`, not starting inside a note.
    pub fn anchored_tail<'a>(&self, generated: &'a [usize], n: usize) -> &'a [usize] {
        if self.is_event() {
            return anchored_tail(generated, n);
        }
        let from = generated.len().saturating_sub(n);
        let inside = generated[from..].iter().take_while(|&&token| {
            self.codec
                .vocab()
                .symbol(token)
                .is_some_and(|symbol| symbol.starts_with(['V', 'D']))
        });
        &generated[from + inside.count()..]
    }

    /// Density for codecs with time shift tokens: the longest and shortest gap
    /// between onsets, as [`DensityShaping`] does with the event format's
    /// durations. The shortest shift always passes the cap and the longest
    /// one the floor. The rest of a gap longer than one shift can be short.
    fn shaping_allows(&self, shaping: &DensityShaping, last: usize, token: usize) -> bool {
        let Some(ticks) = self.shift(token) else {
            return true;
        };
        if shaping.open_with_note && last == BOS_ID {
            return false;
        }
        let shortest = self.shifts.iter().flatten().min().copied().unwrap_or(0);
        let longest = self.longest_shift();
        ticks <= shaping.max_ticks.max(shortest)
            && (self.shift(last).is_some() || ticks >= shaping.min_ticks.min(longest))
    }
}

/// Map an incoming note's velocity to one of the middle duration buckets, for
/// the event format's `N V D` prompt, without letting velocity-127 notes become
/// four-beat drones.
pub fn duration_index_from_velocity(velocity: u8) -> usize {
    (1 + usize::from(velocity) * 10 / 127).min(DURATION_TICKS.len() - 1)
}

pub enum PlayDecoder {
    Event(StreamingDecoder),
    Codec(Box<dyn StreamDecoder>),
}

impl PlayDecoder {
    pub fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        match self {
            Self::Event(decoder) => decoder.push(token, out),
            Self::Codec(decoder) => decoder.push(token, out),
        }
    }

    pub fn tick(&self) -> u64 {
        match self {
            Self::Event(decoder) => decoder.tick(),
            Self::Codec(decoder) => decoder.tick(),
        }
    }
}

/// Picks one token after another, with the format's grammar, the repetition
/// penalty and Density.
pub struct TokenSampler<'a> {
    format: &'a PlayFormat,
    /// `None` for the event format, whose sampler only needs the last token.
    grammar: Option<Box<dyn Grammar>>,
    counts: Vec<u32>,
    last: usize,
    shifts_in_a_row: usize,
    options: SamplingOptions,
    shaping: DensityShaping,
}

impl TokenSampler<'_> {
    pub fn next<R: Rng>(&mut self, rng: &mut R, logits: &[f32]) -> usize {
        let token = match &mut self.grammar {
            None => {
                let counts: &[u32; VOCAB_SIZE] = self
                    .counts
                    .as_slice()
                    .try_into()
                    .expect("the event vocabulary has a fixed size");
                sample_next_token_shaped(rng, logits, self.last, counts, self.options, self.shaping)
            }
            Some(grammar) => {
                let token = sample_masked(
                    rng,
                    logits,
                    |id| {
                        grammar.allowed(id)
                            && self.format.gap_allows(self.shifts_in_a_row, id)
                            && self.format.shaping_allows(&self.shaping, self.last, id)
                    },
                    &self.counts,
                    self.options,
                )
                .unwrap_or(EOS_ID);
                grammar.push(token);
                token
            }
        };
        self.last = token;
        self.shifts_in_a_row = match self.format.shift(token) {
            Some(_) => self.shifts_in_a_row + 1,
            None => 0,
        };
        if let Some(count) = self.counts.get_mut(token) {
            *count = count.saturating_add(1);
        }
        token
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{obeys_grammar, MusicEventKind, PerformanceSpec};
    use crate::density::DensityMode;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn piano() -> PlayFormat {
        PlayFormat::new(&CodecSpec::Performance(PerformanceSpec::piano())).unwrap()
    }

    const PLAIN: SamplingOptions = SamplingOptions {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
    };

    /// Tokens drawn from random logits, after `<BOS>`.
    fn random_tokens(format: &PlayFormat, shaping: DensityShaping, count: usize) -> Vec<usize> {
        let mut rng = StdRng::seed_from_u64(9);
        let mut tokens = vec![BOS_ID];
        let mut sampler = format.sampler(&tokens, PLAIN, shaping);
        for _ in 0..count {
            let mut logits: Vec<f32> = (0..format.codec().vocab().len())
                .map(|_| rng.gen_range(-2.0..2.0))
                .collect();
            logits[EOS_ID] = f32::NEG_INFINITY; // one long phrase
            tokens.push(sampler.next(&mut rng, &logits));
        }
        tokens
    }

    fn onsets(format: &PlayFormat, tokens: &[usize]) -> Vec<u64> {
        let mut decoder = format.decoder();
        let mut events = Vec::new();
        for &token in tokens.iter().take_while(|&&token| token != EOS_ID) {
            decoder.push(token, &mut events);
        }
        let mut onsets: Vec<u64> = events
            .iter()
            .filter(|event| matches!(event.kind, MusicEventKind::NoteOn { .. }))
            .map(|event| event.tick)
            .collect();
        onsets.dedup();
        onsets
    }

    #[test]
    fn event_sampling_is_the_plugins_old_sampler() {
        let format = PlayFormat::new(&CodecSpec::default()).unwrap();
        let shaping = DensityShaping::new(0.5, DensityMode::Cap).opening_with_note();
        let options = SamplingOptions::default();
        let prompt = format.seed(60, 100);
        let mut counts = [0u32; VOCAB_SIZE];
        prompt.iter().for_each(|&token| counts[token] += 1);
        let mut last = *prompt.last().unwrap();
        let mut sampler = format.sampler(&prompt, options, shaping);
        let (mut a, mut b) = (StdRng::seed_from_u64(1), StdRng::seed_from_u64(1));
        let mut noise = StdRng::seed_from_u64(2);
        for _ in 0..500 {
            let logits: Vec<f32> = (0..VOCAB_SIZE)
                .map(|_| noise.gen_range(-3.0..3.0))
                .collect();
            let old = sample_next_token_shaped(&mut a, &logits, last, &counts, options, shaping);
            assert_eq!(sampler.next(&mut b, &logits), old);
            counts[old] += 1;
            last = old;
        }
    }

    #[test]
    fn piano_sampling_follows_the_grammar_and_opens_with_a_note() {
        let format = piano();
        let tokens = random_tokens(&format, DensityShaping::OFF.opening_with_note(), 2000);
        assert!(obeys_grammar(format.codec(), &tokens));
        assert_eq!(onsets(&format, &tokens)[0], 0);
    }

    #[test]
    fn density_limits_the_gaps_between_piano_onsets() {
        let format = piano();
        let gaps = |density| {
            let tokens = random_tokens(
                &format,
                DensityShaping::new(density, DensityMode::Cap),
                3000,
            );
            assert!(obeys_grammar(format.codec(), &tokens));
            let onsets = onsets(&format, &tokens);
            assert!(onsets.len() > 2, "{density}: {onsets:?}");
            onsets.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()
        };
        assert!(gaps(1.0).into_iter().all(|gap| gap <= 24));
        assert!(gaps(0.5).into_iter().all(|gap| gap <= 96));
        assert!(gaps(-0.5).into_iter().all(|gap| gap >= 48));
        assert!(gaps(-1.0).into_iter().all(|gap| gap >= 192));
    }

    /// A model stuck on the longest shift still has to play, also when the
    /// silence began in the prompt.
    #[test]
    fn a_silence_ends_after_three_shifts() {
        let format = piano();
        let t96 = format.codec().vocab().id("T96").unwrap();
        let mut logits = vec![0.0; format.codec().vocab().len()];
        logits[t96] = 50.0;
        logits[EOS_ID] = f32::NEG_INFINITY;
        for silent in 0..6 {
            let mut tokens = format.seed(60, 90);
            tokens.extend(vec![t96; silent]);
            let mut rng = StdRng::seed_from_u64(4);
            let mut sampler = format.sampler(&tokens, PLAIN, DensityShaping::OFF);
            let more: Vec<usize> = (0..200).map(|_| sampler.next(&mut rng, &logits)).collect();
            let shifts = |tokens: &[usize]| {
                let run = tokens.iter().take_while(|&&t| format.shift(t).is_some());
                run.count()
            };
            assert!(shifts(&more) <= MAX_SHIFTS.saturating_sub(silent));
            tokens.extend(&more);
            assert!(obeys_grammar(format.codec(), &tokens));
            let longest = (0..more.len()).map(|from| shifts(&more[from..])).max();
            assert_eq!(longest, Some(MAX_SHIFTS));
        }
    }

    #[test]
    fn a_trigger_note_opens_the_phrase() {
        for format in [piano(), PlayFormat::new(&CodecSpec::default()).unwrap()] {
            let mut decoder = format.decoder();
            let mut events = Vec::new();
            for token in format.seed(64, 90) {
                decoder.push(token, &mut events);
            }
            assert!(matches!(
                events[0].kind,
                MusicEventKind::NoteOn { pitch: 64, .. }
            ));
        }
    }

    #[test]
    fn tails_start_at_a_note_or_a_shift() {
        let format = piano();
        let tokens = format.codec().parse("T4 N60 V9 D8 T3 N62 V9 D8").unwrap();
        assert_eq!(format.anchored_tail(&tokens, 6), &tokens[4..]);
        assert_eq!(format.anchored_tail(&tokens, 4), &tokens[4..]);
        assert_eq!(format.anchored_tail(&tokens, 99), &tokens[..]);
    }

    #[test]
    fn velocity_selects_a_middle_duration_bucket() {
        assert_eq!(duration_index_from_velocity(0), 1);
        assert_eq!(duration_index_from_velocity(64), 6);
        assert_eq!(duration_index_from_velocity(127), 11);
    }
}
