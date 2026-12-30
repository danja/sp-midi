//! When the input is known: the ways of playing with an accompanist.
//!
//! An [`InputMode`] answers two questions about a stretch of time that is about
//! to be made up: how far ahead of it the input is known, and what the input is
//! there. Accompanists only see the answers, so a new way of playing is a new
//! implementation here and works with all of them.

use crate::follow::{InputHistory, BAR};
use crate::midi::Note;

/// The clock when a frame is about to be made up.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    /// Input has been heard up to this tick.
    pub heard: u64,
    /// How far ahead of what is heard the output has to be ready.
    pub lookahead: u64,
    pub frame_ticks: u64,
}

pub trait InputMode: Send {
    /// How many frames ahead of a made-up frame the input is known. Below 0 it is
    /// only known for earlier frames. An accompanist gets the nearest lead it can
    /// use that isn't above this.
    fn lead(&self, clock: &Clock) -> i32;

    /// Whether there is enough input to begin at `tick`.
    fn ready(&self, input: &InputHistory, tick: u64, clock: &Clock) -> bool;

    /// The input for `from..to`, with onsets from `from`. Only asked for stretches
    /// that [`lead`](Self::lead) allows.
    fn notes(&self, input: &InputHistory, from: u64, to: u64, clock: &Clock) -> Vec<Note>;
}

/// Playing along with someone: the input arrives a little too late to answer, so
/// the accompanist has to guess where it's going.
#[derive(Clone, Copy, Debug, Default)]
pub struct Live;

impl InputMode for Live {
    fn lead(&self, clock: &Clock) -> i32 {
        -1 - clock.lookahead.div_ceil(clock.frame_ticks) as i32
    }

    fn ready(&self, input: &InputHistory, _tick: u64, _clock: &Clock) -> bool {
        !input.is_empty()
    }

    fn notes(&self, input: &InputHistory, from: u64, to: u64, clock: &Clock) -> Vec<Note> {
        input.between(from, to, clock.heard)
    }
}

/// The input repeats every `bars` bars: once through to listen, then the last
/// time through says what is coming.
#[derive(Clone, Copy, Debug)]
pub struct Loop {
    pub bars: u32,
}

impl Loop {
    fn length(&self) -> u64 {
        BAR * u64::from(self.bars.max(1))
    }
}

impl InputMode for Loop {
    fn lead(&self, clock: &Clock) -> i32 {
        // All of the loop is known; stay well inside one time through.
        ((self.length() / clock.frame_ticks) as i32).saturating_sub(1)
    }

    fn ready(&self, input: &InputHistory, tick: u64, clock: &Clock) -> bool {
        // The stretch at `tick` has been heard one or more times through ago.
        let from = tick.checked_sub(self.length());
        from.is_some_and(|from| {
            !input
                .between(from, from + self.length(), clock.heard)
                .is_empty()
                && input.first_onset().is_some_and(|onset| from + BAR > onset)
        })
    }

    fn notes(&self, input: &InputHistory, from: u64, to: u64, clock: &Clock) -> Vec<Note> {
        let length = self.length();
        let passes = to.saturating_sub(clock.heard).div_ceil(length).max(1);
        match from.checked_sub(passes * length) {
            Some(start) => input.between(start, start + (to - from), clock.heard),
            None => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock(heard: u64) -> Clock {
        Clock {
            heard,
            lookahead: 67, // 0.35 s at 120 BPM
            frame_ticks: 48,
        }
    }

    #[test]
    fn live_input_is_all_heard_by_the_time_it_is_asked_for() {
        let clock = clock(1000);
        let lead = Live.lead(&clock);
        assert_eq!(lead, -3);
        // The frame to make starts `lookahead` after what is heard.
        let start = (clock.heard + clock.lookahead) as i64;
        let known_to = start + i64::from(lead + 1) * clock.frame_ticks as i64;
        assert!(known_to <= clock.heard as i64);
    }

    #[test]
    fn a_loop_knows_what_comes_next_from_the_last_time_round() {
        let mut input = InputHistory::new();
        for bar in 0..2 {
            input.note_on(bar * BAR, 60 + bar as u8, 90);
            input.note_off(bar * BAR + 90, 60 + bar as u8);
        }
        let mode = Loop { bars: 2 };
        assert!(!mode.ready(&input, BAR, &clock(BAR)));
        let clock = clock(2 * BAR);
        assert!(mode.ready(&input, 2 * BAR, &clock));
        let pitch = |bar: u64| mode.notes(&input, bar * BAR, bar * BAR + 48, &clock)[0].pitch;
        assert_eq!((pitch(2), pitch(3)), (60, 61));
        // Further ahead than one time through still comes from what was heard.
        assert_eq!((pitch(4), pitch(5)), (60, 61));
    }
}
