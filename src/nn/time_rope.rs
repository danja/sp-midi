//! Rotary positions on musical time ("time heads").
//!
//! Ordinary RoPE rotates a head's queries and keys by the token's place in the
//! stream, so attention scores depend on how many tokens apart two tokens are.
//! A time head rotates them by song time instead, so its scores depend on how
//! far apart in ticks two events are: "the same place one bar ago" is the same
//! rotation however many notes came between. Pair `i` of a time head turns
//! once every `24 << i` ticks (a 16th, 8th, beat, half bar, bar, 2, 4 and 8
//! bars at 96 ticks per quarter for a head of 16), so the score is periodic in
//! the distance at each of those lengths.
//!
//! Song time comes from the codec's stream decoder. Shared by the candle
//! transformer (training) and [`super::transformer_cpu`] (the plugin).

use crate::codec::{Codec, StreamDecoder, BOS_ID};

/// Ticks per turn of each rotation pair of a time head with `half` pairs.
pub fn periods(half: usize) -> Vec<u64> {
    (0..half).map(|i| 24u64 << i.min(40)).collect()
}

/// Angle of pair `period` at `tick`, from the tick within the period so it
/// stays exact at any song length.
pub fn angle(tick: u64, period: u64) -> f32 {
    std::f32::consts::TAU * (tick % period) as f32 / period as f32
}

/// Song time token by token. Unlike a bare stream decoder it starts as if a
/// `<BOS>` had been read, so a window replayed from the middle of a stream
/// still gets ticks that advance (only distances between ticks matter).
pub struct TickTracker {
    codec: Box<dyn Codec>,
    decoder: Box<dyn StreamDecoder>,
    scratch: Vec<crate::codec::MusicEvent>,
}

impl TickTracker {
    pub fn new(codec: Box<dyn Codec>) -> Self {
        let mut tracker = Self {
            decoder: codec.stream_decoder(),
            codec,
            scratch: Vec::new(),
        };
        tracker.reset();
        tracker
    }

    pub fn reset(&mut self) {
        self.decoder = self.codec.stream_decoder();
        self.decoder.push(BOS_ID, &mut self.scratch);
        self.scratch.clear();
    }

    /// Read `token` and return the song time after it, which is where the
    /// next token acts.
    pub fn push(&mut self, token: usize) -> u64 {
        self.decoder.push(token, &mut self.scratch);
        self.scratch.clear();
        self.decoder.tick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::CodecSpec;

    #[test]
    fn periods_double_from_a_sixteenth() {
        assert_eq!(periods(8), [24, 48, 96, 192, 384, 768, 1536, 3072]);
        assert!((angle(384 * 1000 + 96, 384) - angle(96, 384)).abs() < 1e-6);
    }

    #[test]
    fn a_tracker_started_mid_stream_still_advances() {
        let codec = CodecSpec::default().build().unwrap();
        let tokens = codec.encode(&[
            crate::midi::Note {
                onset: 0,
                pitch: 36,
                duration: 24,
                velocity: 100,
            },
            crate::midi::Note {
                onset: 96,
                pitch: 38,
                duration: 24,
                velocity: 100,
            },
            crate::midi::Note {
                onset: 192,
                pitch: 36,
                duration: 24,
                velocity: 100,
            },
        ]);
        // Without the <EOS>, which sends the decoder back to tick 0.
        let tokens = &tokens[..tokens.len() - 1];
        let mut whole = TickTracker::new(codec.spec().build().unwrap());
        let full: Vec<u64> = tokens.iter().map(|&t| whole.push(t)).collect();
        // From the second note on, without the <BOS> and the first note.
        let start = tokens
            .iter()
            .position(|&t| t == codec.vocab().id("N38").unwrap())
            .unwrap();
        let mut late = TickTracker::new(codec.spec().build().unwrap());
        let part: Vec<u64> = tokens[start..].iter().map(|&t| late.push(t)).collect();
        let distances = |ticks: &[u64]| -> Vec<i64> {
            ticks
                .windows(2)
                .map(|w| w[1] as i64 - w[0] as i64)
                .collect()
        };
        assert!(full[full.len() - 1] > 0);
        assert_eq!(distances(&full[start..]), distances(&part));
    }
}
