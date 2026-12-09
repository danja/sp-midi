//! The v3 event format behind the [`Codec`] interface. The encoding, grammar
//! and streaming decoder are the existing ones in `tokens` and `runtime`, which
//! the plugin still calls directly.

use super::{Codec, CodecSpec, Grammar, MusicEvent, StreamDecoder, Vocab};
use crate::midi::Note;
use crate::runtime::{token_allowed, StreamingDecoder};
use crate::tokens::{
    encode_stream_with, vocabulary, NoteLengths, DURATION_ID_END, DURATION_ID_START,
    DURATION_TICKS, EOS_ID, REST_ID, TICKS_PER_QUARTER,
};

pub struct EventCodec {
    drum_lengths: bool,
    vocab: Vocab,
}

impl EventCodec {
    pub fn new(drum_lengths: bool) -> Self {
        let mut builder = Vocab::builder();
        // `tokens::vocabulary` already starts with the shared specials.
        builder.section(vocabulary().into_iter().skip(3));
        let vocab = builder.build();
        debug_assert_eq!(vocab.symbols(), vocabulary().as_slice());
        Self {
            drum_lengths,
            vocab,
        }
    }

    fn lengths(&self) -> NoteLengths {
        if self.drum_lengths {
            NoteLengths::UntilNext {
                max_gap: 4 * TICKS_PER_QUARTER,
                last: TICKS_PER_QUARTER / 4,
            }
        } else {
            NoteLengths::Played
        }
    }
}

impl Codec for EventCodec {
    fn spec(&self) -> CodecSpec {
        CodecSpec::Event {
            drum_lengths: self.drum_lengths,
        }
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    fn encode(&self, notes: &[Note]) -> Vec<usize> {
        let (stream, _) = encode_stream_with(notes, self.lengths());
        self.vocab
            .parse(&stream)
            .expect("encoder emits known symbols")
    }

    fn grammar(&self) -> Box<dyn Grammar> {
        Box::new(EventGrammar::new())
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(EventStreamDecoder {
            grammar: EventGrammar::new(),
            inner: StreamingDecoder::new(),
        })
    }
}

/// The v3 grammar only needs the previous token.
/// The v3 grammar ([`token_allowed`]) plus one rule that needs more than the
/// previous token: consecutive rests get strictly shorter. The encoder writes
/// a silence as the largest buckets first (see `push_exact_rest`), so `R D16
/// R D16` never occurs in data, and the largest bucket only repeats for gaps
/// over 8192 ticks. Without this, models with phase features looped on
/// one-bar rests, which leave every phase input unchanged.
struct EventGrammar {
    last: usize,
    /// Bucket of the rest just completed, while rests are being chained.
    previous_rest: Option<usize>,
}

impl EventGrammar {
    fn new() -> Self {
        Self {
            last: EOS_ID,
            previous_rest: None,
        }
    }
}

impl Grammar for EventGrammar {
    fn allowed(&self, token: usize) -> bool {
        if !token_allowed(self.last, token) {
            return false;
        }
        match (self.last == REST_ID, self.previous_rest) {
            (true, Some(previous)) => {
                let bucket = token - DURATION_ID_START;
                let largest = DURATION_TICKS.len() - 1;
                bucket < previous || (bucket == largest && previous == largest)
            }
            _ => true,
        }
    }

    fn push(&mut self, token: usize) {
        if self.last == REST_ID && token >= DURATION_ID_START && token < DURATION_ID_END {
            self.previous_rest = Some(token - DURATION_ID_START);
        } else if token != REST_ID {
            self.previous_rest = None;
        }
        self.last = token;
    }
}

struct EventStreamDecoder {
    grammar: EventGrammar,
    inner: StreamingDecoder,
}

impl StreamDecoder for EventStreamDecoder {
    fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        if self.grammar.allowed(token) {
            self.grammar.push(token);
            self.inner.push(token, out);
        }
    }

    fn tick(&self) -> u64 {
        self.inner.tick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::{decode_stream, encode_stream};

    fn note(onset: u32, pitch: u8) -> Note {
        Note {
            onset,
            pitch,
            duration: 24,
            velocity: 96,
        }
    }

    #[test]
    fn matches_the_legacy_encoder_and_decoder() {
        let codec = EventCodec::new(false);
        let notes = [note(0, 36), note(0, 42), note(48, 42), note(100, 38)];
        let tokens = codec.encode(&notes);
        let (legacy, _) = encode_stream(&notes);
        assert_eq!(codec.render(&tokens), legacy);
        codec.validate(&tokens).expect("valid");
        assert_eq!(codec.decode(&tokens), decode_stream(&legacy).unwrap());
    }

    #[test]
    fn consecutive_rests_must_shrink() {
        let codec = EventCodec::new(false);
        let id = |s: &str| codec.vocab().id(s).unwrap();
        let mut grammar = codec.grammar();
        for token in [id("<BOS>"), id("R"), id("D16")] {
            assert!(grammar.allowed(token));
            grammar.push(token);
        }
        grammar.push(id("R"));
        assert!(!grammar.allowed(id("D16")), "no repeated one-bar rests");
        assert!(!grammar.allowed(id("D17")));
        assert!(grammar.allowed(id("D15")));
        grammar.push(id("D10"));
        // A note resets the chain.
        for token in [id("N36"), id("V5"), id("D8"), id("R")] {
            grammar.push(token);
        }
        assert!(grammar.allowed(id("D16")));
        // The largest bucket may repeat for very long gaps.
        for token in [id("D25"), id("R")] {
            grammar.push(token);
        }
        assert!(grammar.allowed(id("D25")));

        // Encoded long silences obey the rule.
        let notes = [
            Note {
                onset: 0,
                pitch: 36,
                duration: 24,
                velocity: 96,
            },
            Note {
                onset: 24 + 20_000 + 777,
                pitch: 36,
                duration: 24,
                velocity: 96,
            },
        ];
        codec.validate(&codec.encode(&notes)).expect("valid");
    }
}
