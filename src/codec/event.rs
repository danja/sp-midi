//! The v3 event format behind the [`Codec`] interface. The encoding, grammar
//! and streaming decoder are the existing ones in `tokens` and `runtime`, which
//! the plugin still calls directly.

use super::{Codec, CodecSpec, Grammar, MusicEvent, StreamDecoder, Vocab};
use crate::midi::Note;
use crate::runtime::{token_allowed, StreamingDecoder};
use crate::tokens::{encode_stream_with, vocabulary, NoteLengths, EOS_ID, TICKS_PER_QUARTER};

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
        Box::new(EventGrammar { last: EOS_ID })
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(EventStreamDecoder {
            grammar: EventGrammar { last: EOS_ID },
            inner: StreamingDecoder::new(),
        })
    }
}

/// The v3 grammar only needs the previous token.
struct EventGrammar {
    last: usize,
}

impl Grammar for EventGrammar {
    fn allowed(&self, token: usize) -> bool {
        token_allowed(self.last, token)
    }

    fn push(&mut self, token: usize) {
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
}
