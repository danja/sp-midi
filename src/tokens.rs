//! Canonical token vocabulary and string encoding for extracted note events.
//!
//! The on-disk representation is deliberately human-readable:
//! `<BOS> N60 D8 R D4 N64 D6 <EOS>`.

use crate::midi::Note;

/// Normalized timing resolution: ticks per quarter note.
pub const TICKS_PER_QUARTER: u32 = 96;

/// Duration buckets in normalized ticks. Extended beyond two whole notes to
/// reduce clamping on long notes in the full LMD corpus.
pub const DURATION_TICKS: [u32; 26] = [
    1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048,
    3072, 4096, 6144, 8192,
];

pub const NOTE_COUNT: usize = 128;
pub const VELOCITY_BINS: usize = 8;
pub const REST_TOKEN: &str = "R";
pub const BOS_TOKEN: &str = "<BOS>";
pub const EOS_TOKEN: &str = "<EOS>";
pub const PAD_TOKEN: &str = "<PAD>";

pub const SPECIAL_TOKENS: [&str; 3] = [BOS_TOKEN, EOS_TOKEN, PAD_TOKEN];

// IDs follow `vocabulary()` order and are stable across checkpoints.
pub const BOS_ID: usize = 0;
pub const EOS_ID: usize = 1;
pub const PAD_ID: usize = 2;
pub const REST_ID: usize = 3;
pub const NOTE_ID_START: usize = REST_ID + 1;
pub const VELOCITY_ID_START: usize = NOTE_ID_START + NOTE_COUNT;
pub const DURATION_ID_START: usize = VELOCITY_ID_START + VELOCITY_BINS;
pub const VOCAB_SIZE: usize = DURATION_ID_START + DURATION_TICKS.len();

/// Quantize a duration to the nearest bucket.
///
/// Returns `(bucket index, bucket ticks in normalized ticks, overflowed)`.
/// Overflow means the input was longer than the largest bucket; it was clamped.
pub fn quantize_duration(ticks: u32) -> (usize, u32, bool) {
    let mut best = 0usize;
    let mut best_diff = u64::MAX;
    for (i, bucket) in DURATION_TICKS.iter().enumerate() {
        let diff = (i64::from(ticks) - i64::from(*bucket)).unsigned_abs();
        if diff < best_diff {
            best_diff = diff;
            best = i;
        }
    }
    (
        best,
        DURATION_TICKS[best],
        ticks > DURATION_TICKS[DURATION_TICKS.len() - 1],
    )
}

pub fn note_token(pitch: u8) -> String {
    format!("N{pitch}")
}

pub fn velocity_token(index: usize) -> String {
    format!("V{index}")
}

pub fn duration_token(index: usize) -> String {
    format!("D{index}")
}

/// Quantize a MIDI velocity (1..=127) into a velocity bin.
pub fn quantize_velocity(velocity: u8) -> usize {
    let velocity = velocity.clamp(1, 127) as usize;
    ((velocity - 1) * VELOCITY_BINS / 127).min(VELOCITY_BINS - 1)
}

/// Representative MIDI velocity for a velocity bin.
pub fn velocity_bin_value(index: usize) -> u8 {
    let index = index.min(VELOCITY_BINS - 1);
    let value = 1 + (index * 127 + VELOCITY_BINS / 2) / VELOCITY_BINS;
    value.clamp(1, 127) as u8
}

/// All symbols in ID order. Keep this stable: checkpoints depend on it.
pub fn vocabulary() -> Vec<String> {
    let mut symbols = Vec::with_capacity(3 + 1 + NOTE_COUNT + VELOCITY_BINS + DURATION_TICKS.len());
    symbols.extend(SPECIAL_TOKENS.iter().map(|s| (*s).to_string()));
    symbols.push(REST_TOKEN.to_string());
    for pitch in 0..NOTE_COUNT {
        symbols.push(note_token(pitch as u8));
    }
    for index in 0..VELOCITY_BINS {
        symbols.push(velocity_token(index));
    }
    for index in 0..DURATION_TICKS.len() {
        symbols.push(duration_token(index));
    }
    symbols
}

/// Encode sorted note events as one canonical token stream.
///
/// Returns the stream and the number of durations that overflowed the table.
pub fn encode_stream(notes: &[Note]) -> (String, usize) {
    let mut sorted = notes.to_vec();
    sorted.sort_by_key(|note| (note.onset, note.pitch));

    let mut pieces: Vec<String> = vec![BOS_TOKEN.to_string()];
    let mut cursor = 0u32;
    let mut overflows = 0usize;

    for (i, note) in sorted.iter().enumerate() {
        if note.onset > cursor {
            let (index, ticks, overflowed) = quantize_duration(note.onset - cursor);
            overflows += usize::from(overflowed);
            pieces.push(REST_TOKEN.to_string());
            pieces.push(duration_token(index));
            cursor += ticks;
        }

        // Prevent a note from running into the next onset, which would create
        // an incoherent stream when decoded back into events.
        let limit = sorted
            .get(i + 1)
            .map(|next| next.onset.saturating_sub(note.onset))
            .unwrap_or(0);
        let duration = if limit > 0 {
            note.duration.min(limit)
        } else {
            note.duration
        };
        if duration == 0 {
            continue;
        }

        let (duration_index, ticks, overflowed) = quantize_duration(duration);
        overflows += usize::from(overflowed);
        let velocity_index = quantize_velocity(note.velocity);
        pieces.push(note_token(note.pitch));
        pieces.push(velocity_token(velocity_index));
        pieces.push(duration_token(duration_index));
        cursor = note.onset + ticks;
    }

    pieces.push(EOS_TOKEN.to_string());
    (pieces.join(" "), overflows)
}

/// Decode a canonical stream back into note events.
///
/// This validates the grammar and is used to check generated output. Timing is
/// approximate because durations and velocities were quantized on encoding.
pub fn decode_stream(stream: &str) -> Result<Vec<Note>, String> {
    let mut parts = stream.split_whitespace();
    if parts.next() != Some(BOS_TOKEN) {
        return Err("stream must start with <BOS>".to_string());
    }

    let mut notes = Vec::new();
    let mut cursor = 0u32;
    while let Some(symbol) = parts.next() {
        if symbol == EOS_TOKEN {
            if parts.next().is_some() {
                return Err("symbols found after <EOS>".to_string());
            }
            return Ok(notes);
        }

        let pitch = if let Some(raw) = symbol.strip_prefix('N') {
            let pitch: u8 = raw
                .parse()
                .map_err(|_| format!("bad pitch symbol: {symbol}"))?;
            if usize::from(pitch) >= NOTE_COUNT {
                return Err(format!("pitch out of range: {symbol}"));
            }
            Some(pitch)
        } else if symbol == REST_TOKEN {
            None
        } else {
            return Err(format!("expected note or rest, found: {symbol}"));
        };

        let velocity = if pitch.is_some() {
            let velocity_symbol = parts
                .next()
                .ok_or_else(|| format!("missing velocity after {symbol}"))?;
            let index: usize = velocity_symbol
                .strip_prefix('V')
                .and_then(|raw| raw.parse().ok())
                .ok_or_else(|| format!("bad velocity symbol: {velocity_symbol}"))?;
            if index >= VELOCITY_BINS {
                return Err(format!("velocity bucket out of range: {velocity_symbol}"));
            }
            velocity_bin_value(index)
        } else {
            0
        };

        let duration_symbol = parts
            .next()
            .ok_or_else(|| format!("missing duration after {symbol}"))?;
        let index: usize = duration_symbol
            .strip_prefix('D')
            .and_then(|raw| raw.parse().ok())
            .ok_or_else(|| format!("bad duration symbol: {duration_symbol}"))?;
        let ticks = *DURATION_TICKS
            .get(index)
            .ok_or_else(|| format!("duration bucket out of range: {duration_symbol}"))?;

        if let Some(pitch) = pitch {
            notes.push(Note {
                onset: cursor,
                pitch,
                duration: ticks,
                velocity,
            });
        }
        cursor += ticks;
    }
    Err("stream is missing <EOS>".to_string())
}

/// Extract a valid token sequence from arbitrary model output.
///
/// Keeps only complete note triples `(N, V, D)` and rest pairs `(R, D)`, wrapped
/// in `<BOS>`/`<EOS>`. Returns the repaired IDs and the number of dropped tokens.
pub fn repair_tokens(tokens: &[usize]) -> (Vec<usize>, usize) {
    let mut repaired = vec![BOS_ID];
    let mut dropped = 0usize;
    let mut index = 0usize;

    while index < tokens.len() {
        let token = tokens[index];
        if [BOS_ID, EOS_ID, PAD_ID].contains(&token) {
            index += 1;
            continue;
        }
        if token == REST_ID {
            if let Some(next) = tokens.get(index + 1).copied() {
                if (DURATION_ID_START..VOCAB_SIZE).contains(&next) {
                    repaired.push(token);
                    repaired.push(next);
                    index += 2;
                    continue;
                }
            }
            dropped += 1;
            index += 1;
            continue;
        }
        if (NOTE_ID_START..VELOCITY_ID_START).contains(&token) {
            let vel = tokens.get(index + 1).copied();
            let dur = tokens.get(index + 2).copied();
            if matches!(vel, Some(v) if (VELOCITY_ID_START..DURATION_ID_START).contains(&v))
                && matches!(dur, Some(d) if (DURATION_ID_START..VOCAB_SIZE).contains(&d))
            {
                repaired.push(token);
                repaired.push(vel.unwrap());
                repaired.push(dur.unwrap());
                index += 3;
                continue;
            }
            dropped += 1;
            index += 1;
            continue;
        }
        dropped += 1;
        index += 1;
    }

    repaired.push(EOS_ID);
    (repaired, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizes_known_durations() {
        assert_eq!(quantize_duration(96), (12, 96, false));
        assert_eq!(quantize_duration(1), (0, 1, false));
        assert_eq!(quantize_duration(500), (17, 512, false));
        assert_eq!(quantize_duration(20_000), (25, 8192, true));
    }

    #[test]
    fn vocabulary_size_and_order() {
        let vocab = vocabulary();
        assert_eq!(vocab.len(), 3 + 1 + 128 + 8 + 26);
        assert_eq!(&vocab[..4], &["<BOS>", "<EOS>", "<PAD>", "R"]);
        assert_eq!(vocab[NOTE_ID_START], "N0");
        assert_eq!(vocab[NOTE_ID_START + 127], "N127");
        assert_eq!(vocab[VELOCITY_ID_START], "V0");
        assert_eq!(vocab[VELOCITY_ID_START + 7], "V7");
        assert_eq!(vocab[DURATION_ID_START], "D0");
        assert_eq!(vocab[VOCAB_SIZE - 1], "D25");
    }

    #[test]
    fn encodes_chord_and_rest() {
        let notes = [
            Note {
                onset: 0,
                pitch: 60,
                duration: 96,
                velocity: 100,
            },
            Note {
                onset: 0,
                pitch: 64,
                duration: 96,
                velocity: 80,
            },
            Note {
                onset: 192,
                pitch: 67,
                duration: 48,
                velocity: 64,
            },
        ];
        let (stream, overflows) = encode_stream(&notes);
        assert_eq!(overflows, 0);
        assert_eq!(stream, "<BOS> N60 V6 D12 N64 V4 D12 R D12 N67 V3 D10 <EOS>");
    }

    #[test]
    fn decodes_encoded_stream() {
        let notes = [
            Note {
                onset: 0,
                pitch: 60,
                duration: 96,
                velocity: 100,
            },
            Note {
                onset: 192,
                pitch: 67,
                duration: 48,
                velocity: 64,
            },
        ];
        let (stream, _) = encode_stream(&notes);
        let decoded = decode_stream(&stream).expect("valid stream");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].pitch, 60);
        assert_eq!(decoded[1].pitch, 67);
        assert_eq!(decoded[0].duration, 96);
        assert_eq!(decoded[1].onset, 192);
        assert_eq!(
            decoded[0].velocity,
            velocity_bin_value(quantize_velocity(100))
        );
    }

    #[test]
    fn rejects_malformed_streams() {
        assert!(decode_stream("N60 V6 D12 <EOS>").is_err());
        assert!(decode_stream("<BOS> N60 D12 <EOS>").is_err());
        assert!(decode_stream("<BOS> N60 V9 D12 <EOS>").is_err());
        assert!(decode_stream("<BOS> N60 V6 D99 <EOS>").is_err());
        assert!(decode_stream("<BOS> N60 V6 D12").is_err());
    }

    #[test]
    fn repairs_invalid_model_output() {
        let raw = [
            BOS_ID,
            NOTE_ID_START + 60,
            NOTE_ID_START + 61,
            VELOCITY_ID_START + 4,
            DURATION_ID_START + 12,
            PAD_ID,
            REST_ID,
            DURATION_ID_START + 4,
            DURATION_ID_START + 2,
            EOS_ID,
        ];
        let (repaired, dropped) = repair_tokens(&raw);
        assert_eq!(dropped, 2);
        assert_eq!(
            repaired,
            vec![
                BOS_ID,
                NOTE_ID_START + 61,
                VELOCITY_ID_START + 4,
                DURATION_ID_START + 12,
                REST_ID,
                DURATION_ID_START + 4,
                EOS_ID,
            ]
        );
    }

    #[test]
    fn vocabulary_constants_agree() {
        let vocab = vocabulary();
        assert_eq!(vocab.len(), VOCAB_SIZE);
        assert_eq!(vocab[BOS_ID], BOS_TOKEN);
        assert_eq!(vocab[EOS_ID], EOS_TOKEN);
        assert_eq!(vocab[REST_ID], REST_TOKEN);
        assert_eq!(vocab[NOTE_ID_START], "N0");
        assert_eq!(vocab[VELOCITY_ID_START], "V0");
        assert_eq!(vocab[DURATION_ID_START], "D0");
    }
}
