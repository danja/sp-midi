//! Density shaping at sampling time: make the *model* play denser or sparser,
//! instead of adding notes after it has spoken (compare `infill`).
//!
//! Two mechanisms, both acting on the event format's token IDs:
//!
//! - **Tilt** (soft): exponential tilting of the next-token distribution,
//!   `p'(x) ∝ p(x)·exp(β·f(x))`, i.e. a bias `β·f(x)` added to the logits.
//!   `f` favours short note lengths and the same-onset prefix `S` (more,
//!   and more simultaneous, hits) and disfavours long lengths, rests and
//!   `<EOS>`. `β = 0` leaves the model untouched.
//! - **Cap** (hard): durations longer than a cap are masked out, so the next
//!   event has to come sooner. The cap falls geometrically with density.
//!
//! Below 0 both work the other way, to play sparser. The tilt changes sign,
//! favouring long lengths and rests and disfavouring the same-onset prefix
//! (it leaves `<EOS>` alone, so phrases don't end sooner). The cap becomes a
//! floor: durations shorter than it are masked out, so the next event has to
//! wait. A duration is the time to the next event, so the floor is the
//! shortest gap between onsets; hits that start together are still allowed.
//!
//! `opening_with_note` is separate: a new phrase may not start with a rest.
//! Tracks in Lakh often have bars of silence before they come in, melodic ones
//! especially, and models learn that, which sounds like a fault in live use.
//!
//! In all of these, the model still chooses *what* plays (pitch, drum, velocity);
//! shaping only moves *when*.

use serde::{Deserialize, Serialize};

use crate::tokens::{
    BOS_ID, DURATION_ID_END, DURATION_ID_START, DURATION_TICKS, EOS_ID, REST_ID, SAME_ID,
    VELOCITY_ID_START,
};

/// Tilt strength at density 1, in nats per doubling of length (see `bias`).
/// A first version at 3.0 that also rewarded sub-16th lengths made the model
/// machine-gun 1-tick notes and destroyed the grid at density 0.25.
const TILT_MAX: f32 = 1.5;
/// A 16th note: lengths above it are disfavoured; shorter ones are left to
/// the model (rewarding them breaks the grid).
const REFERENCE_TICKS: f32 = 24.0;
/// The cap runs from a bar (density just above 0) to a 16th (density 1),
/// halving every quarter of the range: bar, half bar, beat, 8th, 16th.
const CAP_LONGEST: f32 = 384.0;
/// The floor runs from a 32nd (density just below 0) to a half bar (density
/// -1), doubling every quarter of the range: 16th at -0.25, 8th at -0.5, beat
/// at -0.75.
const FLOOR_SHORTEST: f32 = 12.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum DensityMode {
    /// Soft logit bias only.
    #[default]
    Tilt,
    /// Hard length cap only.
    Cap,
    /// Both.
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityShaping {
    /// β: bias in nats per doubling of length.
    pub tilt: f32,
    /// Longest allowed note or rest length, in ticks.
    pub max_ticks: u32,
    /// Shortest allowed note or rest length, in ticks (density below 0).
    pub min_ticks: u32,
    /// Forbid a rest (or `<EOS>`) straight after `<BOS>`.
    pub open_with_note: bool,
}

impl Default for DensityShaping {
    fn default() -> Self {
        Self::OFF
    }
}

impl DensityShaping {
    pub const OFF: Self = Self {
        tilt: 0.0,
        max_ticks: u32::MAX,
        min_ticks: 0,
        open_with_note: false,
    };

    /// `density` in -1..=1: 0 is off, above it plays more often, below it
    /// less often.
    pub fn new(density: f32, mode: DensityMode) -> Self {
        let d = if density.is_finite() {
            density.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if d == 0.0 {
            return Self::OFF;
        }
        if d < 0.0 {
            let tilt = match mode {
                DensityMode::Tilt | DensityMode::Both => TILT_MAX * d,
                DensityMode::Cap => 0.0,
            };
            let min_ticks = match mode {
                DensityMode::Cap | DensityMode::Both => {
                    (FLOOR_SHORTEST * 16f32.powf(-d)).round() as u32
                }
                DensityMode::Tilt => 0,
            };
            return Self {
                tilt,
                min_ticks,
                ..Self::OFF
            };
        }
        let tilt = match mode {
            DensityMode::Tilt | DensityMode::Both => TILT_MAX * d,
            DensityMode::Cap => 0.0,
        };
        let max_ticks = match mode {
            DensityMode::Cap | DensityMode::Both => {
                (CAP_LONGEST * 2f32.powf(-4.0 * d)).round() as u32
            }
            DensityMode::Tilt => u32::MAX,
        };
        Self {
            tilt,
            max_ticks,
            ..Self::OFF
        }
    }

    /// The same shaping, with phrases that start on a note.
    pub fn opening_with_note(self) -> Self {
        Self {
            open_with_note: true,
            ..self
        }
    }

    pub fn is_off(&self) -> bool {
        self.tilt == 0.0
            && self.max_ticks == u32::MAX
            && self.min_ticks == 0
            && !self.open_with_note
    }

    /// Is `last` followed by a duration (after a note's velocity or `R`)?
    fn choosing_duration(last: usize) -> bool {
        (VELOCITY_ID_START..DURATION_ID_START).contains(&last) || last == REST_ID
    }

    /// Is `last` at a point where a new note or rest may start?
    fn at_unit_start(last: usize) -> bool {
        (DURATION_ID_START..DURATION_ID_END).contains(&last) || last == BOS_ID
    }

    /// Logit bias for `token` after `last`.
    pub fn bias(&self, last: usize, token: usize) -> f32 {
        if self.tilt == 0.0 {
            return 0.0;
        }
        if Self::choosing_duration(last) && (DURATION_ID_START..DURATION_ID_END).contains(&token) {
            let ticks = DURATION_TICKS[token - DURATION_ID_START] as f32;
            // -β per doubling above a 16th; shorter lengths unchanged.
            return -self.tilt * (ticks / REFERENCE_TICKS).log2().max(0.0);
        }
        if Self::at_unit_start(last) {
            return match token {
                SAME_ID => 0.25 * self.tilt,
                REST_ID => -0.5 * self.tilt,
                // Sparser shouldn't mean shorter phrases.
                EOS_ID => -self.tilt.max(0.0),
                _ => 0.0,
            };
        }
        0.0
    }

    /// Whether the cap and the opening rule allow `token` after `last`.
    pub fn allows(&self, last: usize, token: usize) -> bool {
        if self.open_with_note && last == BOS_ID && matches!(token, REST_ID | EOS_ID) {
            return false;
        }
        if (self.max_ticks == u32::MAX && self.min_ticks == 0) || !Self::choosing_duration(last) {
            return true;
        }
        match token.checked_sub(DURATION_ID_START) {
            Some(index) if index < DURATION_TICKS.len() => {
                // The 1-tick bucket always passes the cap, and the longest
                // bucket the floor, so a duration exists either way.
                let ticks = DURATION_TICKS[index];
                (index == 0 || ticks <= self.max_ticks)
                    && (index == DURATION_TICKS.len() - 1 || ticks >= self.min_ticks)
            }
            _ => true,
        }
    }

    /// Apply the bias to logits in place.
    pub fn shape(&self, last: usize, logits: &mut [f32]) {
        if self.tilt == 0.0 {
            return;
        }
        for (token, logit) in logits.iter_mut().enumerate() {
            *logit += self.bias(last, token);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::{NOTE_ID_START, VOCAB_SIZE};

    fn d(index: usize) -> usize {
        DURATION_ID_START + index
    }

    #[test]
    fn opening_rule_only_applies_after_bos() {
        let shaping = DensityShaping::OFF.opening_with_note();
        assert!(!shaping.is_off());
        assert!(!shaping.allows(BOS_ID, REST_ID));
        assert!(!shaping.allows(BOS_ID, EOS_ID));
        assert!(shaping.allows(BOS_ID, SAME_ID));
        assert!(shaping.allows(BOS_ID, NOTE_ID_START));
        assert!(shaping.allows(d(5), REST_ID));
        assert!(DensityShaping::OFF.allows(BOS_ID, REST_ID));
    }

    #[test]
    fn off_changes_nothing() {
        let shaping = DensityShaping::new(0.0, DensityMode::Both);
        assert!(shaping.is_off());
        let mut logits = vec![0.5; VOCAB_SIZE];
        shaping.shape(VELOCITY_ID_START, &mut logits);
        assert!(logits.iter().all(|x| *x == 0.5));
        assert!((0..VOCAB_SIZE).all(|t| shaping.allows(REST_ID, t)));
    }

    #[test]
    fn tilt_favours_short_lengths_and_simultaneous_hits() {
        let shaping = DensityShaping::new(1.0, DensityMode::Tilt);
        let sixteenth = DURATION_TICKS.iter().position(|t| *t == 24).unwrap();
        let bar = DURATION_TICKS.iter().position(|t| *t == 384).unwrap();
        let after_velocity = VELOCITY_ID_START + 3;
        assert_eq!(shaping.bias(after_velocity, d(sixteenth)), 0.0);
        assert!((shaping.bias(after_velocity, d(bar)) + 4.0 * TILT_MAX).abs() < 1e-4);
        assert_eq!(
            shaping.bias(after_velocity, d(0)),
            0.0,
            "no reward below a 16th"
        );
        assert!(shaping.bias(d(5), SAME_ID) > 0.0);
        assert!(shaping.bias(d(5), REST_ID) < 0.0);
        assert!(shaping.bias(d(5), EOS_ID) < 0.0);
        assert_eq!(shaping.bias(d(5), NOTE_ID_START + 36), 0.0);
        // Velocities and pitches are the model's choice.
        assert_eq!(shaping.bias(NOTE_ID_START + 36, VELOCITY_ID_START + 2), 0.0);
    }

    #[test]
    fn cap_falls_with_density_and_always_leaves_a_duration() {
        let caps: Vec<u32> = [0.25, 0.5, 0.75, 1.0]
            .iter()
            .map(|&d| DensityShaping::new(d, DensityMode::Cap).max_ticks)
            .collect();
        assert_eq!(caps, vec![192, 96, 48, 24], "half bar, beat, 8th, 16th");
        assert_eq!(DensityShaping::new(0.5, DensityMode::Cap).tilt, 0.0);
        let full = DensityShaping::new(1.0, DensityMode::Cap);
        let long = DURATION_TICKS.iter().position(|t| *t == 384).unwrap();
        assert!(!full.allows(REST_ID, d(long)));
        assert!(full.allows(REST_ID, d(0)));
        assert!(
            full.allows(NOTE_ID_START, VELOCITY_ID_START),
            "only durations are capped"
        );
    }

    #[test]
    fn below_zero_plays_sparser() {
        let floors: Vec<u32> = [-0.25f32, -0.5, -0.75, -1.0]
            .iter()
            .map(|&d| DensityShaping::new(d, DensityMode::Cap).min_ticks)
            .collect();
        assert_eq!(floors, [24, 48, 96, 192]);
        let floor = DensityShaping::new(-0.5, DensityMode::Cap);
        assert_eq!(floor.max_ticks, u32::MAX);
        assert_eq!(floor.tilt, 0.0);
        // An 8th floor: a 16th is masked, an 8th and longer pass.
        assert!(!floor.allows(VELOCITY_ID_START, d(8)));
        assert!(floor.allows(VELOCITY_ID_START, d(10)));
        assert!(floor.allows(REST_ID, d(12)));
        // Only durations are limited, and only where one is due.
        assert!(floor.allows(d(3), SAME_ID));
        assert!(floor.allows(d(3), NOTE_ID_START));
        // Even the strongest floor leaves a duration.
        let strongest = DensityShaping::new(-1.0, DensityMode::Cap);
        assert!((DURATION_ID_START..DURATION_ID_END).any(|t| strongest.allows(REST_ID, t)));
        assert_eq!(DensityShaping::new(-3.0, DensityMode::Cap), strongest);

        let tilt = DensityShaping::new(-1.0, DensityMode::Tilt);
        assert_eq!(tilt.min_ticks, 0);
        assert!(tilt.bias(VELOCITY_ID_START, d(12)) > 0.0);
        assert!(tilt.bias(d(5), REST_ID) > 0.0);
        assert!(tilt.bias(d(5), SAME_ID) < 0.0);
        assert_eq!(tilt.bias(d(5), EOS_ID), 0.0);
    }
}
