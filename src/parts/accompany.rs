//! Accompanists and the [`Band`] that plays one with an input mode.

use anyhow::Result;
use rand::rngs::StdRng;

use super::mode::{Clock, InputMode};
use super::{RoleNote, RoleSet};
use crate::codec::Setup;
use crate::follow::InputHistory;
use crate::runtime::SamplingOptions;

/// How the player wants it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    pub sampling: SamplingOptions,
    /// -1 to 1, 0 for the accompanist's own.
    pub density: f32,
}

/// One frame to make up.
pub struct Moment<'a> {
    /// Frame number on the timeline; frame 0 starts a bar.
    pub frame: u64,
    pub setup: Setup,
    /// The input in a frame of the timeline, with onsets from its start. Known
    /// for frames up to `frame + setup.lead`.
    pub input: &'a dyn Fn(i64) -> Vec<RoleNote>,
    pub style: Style,
}

/// Makes up parts to go with an input, a frame at a time and in order.
pub trait Accompanist: Send {
    fn frame_ticks(&self) -> u32;
    /// The leads it can work with, in frames.
    fn leads(&self) -> &[i32];
    /// Forget what was played.
    fn restart(&mut self);
    /// The notes that start in `moment.frame`, with onsets from its start.
    fn frame(&mut self, moment: &Moment, rng: &mut StdRng) -> Result<Vec<RoleNote>>;
}

/// An accompanist, the way its input is known, and where they have got to.
pub struct Band {
    pub accompanist: Box<dyn Accompanist>,
    pub mode: Box<dyn InputMode>,
    /// What the input is, and what to add.
    given: RoleSet,
    wanted: RoleSet,
    frame: u64,
    /// The lead stays the same from one restart to the next.
    lead: Option<i32>,
}

/// A note on the timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedNote {
    pub tick: u64,
    /// Its onset is 0.
    pub note: RoleNote,
}

impl Band {
    /// `wanted` can include a role in `given`; it is left out.
    pub fn new(
        accompanist: Box<dyn Accompanist>,
        mode: Box<dyn InputMode>,
        given: RoleSet,
        wanted: RoleSet,
    ) -> Self {
        Self {
            accompanist,
            mode,
            given,
            wanted: RoleSet::of(wanted.iter().filter(|&role| !given.contains(role))),
            frame: 0,
            lead: None,
        }
    }

    pub fn frame_ticks(&self) -> u64 {
        u64::from(self.accompanist.frame_ticks())
    }

    /// Everything before this has been made up.
    pub fn tick(&self) -> u64 {
        self.frame * self.frame_ticks()
    }

    /// Carry on from the frame `tick` is in.
    pub fn restart(&mut self, tick: u64) {
        self.accompanist.restart();
        self.frame = tick / self.frame_ticks();
        self.lead = None;
    }

    /// Whether it is playing, or still waiting for enough input.
    pub fn is_playing(&self) -> bool {
        self.lead.is_some()
    }

    /// Make up the next frame. The input can have more than one role only if it
    /// is split by the caller; all of `input` is taken as the roles in `given`.
    pub fn next(
        &mut self,
        input: &InputHistory,
        heard: u64,
        lookahead: u64,
        style: Style,
        rng: &mut StdRng,
    ) -> Result<Vec<TimedNote>> {
        let ticks = self.frame_ticks();
        let clock = Clock {
            heard,
            lookahead,
            frame_ticks: ticks,
        };
        let start = self.tick();
        let frame = self.frame;
        self.frame += 1;
        let Some(role) = self.given.iter().next() else {
            return Ok(Vec::new());
        };
        if self.wanted.is_empty() {
            return Ok(Vec::new());
        }
        if self.lead.is_none() && self.mode.ready(input, start, &clock) {
            let known = self.mode.lead(&clock);
            let leads = self.accompanist.leads();
            let usable = leads.iter().copied().filter(|&lead| lead <= known).max();
            // A lookahead longer than any lead: the input shown will have gaps.
            self.lead = usable.or(leads.iter().copied().min());
        }
        let Some(lead) = self.lead else {
            return Ok(Vec::new());
        };
        let mode = &self.mode;
        let notes_in = |frame: i64| -> Vec<RoleNote> {
            let Ok(frame) = u64::try_from(frame) else {
                return Vec::new();
            };
            let notes = mode.notes(input, frame * ticks, (frame + 1) * ticks, &clock);
            notes
                .into_iter()
                .map(|note| RoleNote { role, note })
                .collect()
        };
        let moment = Moment {
            frame,
            setup: Setup {
                lead,
                given: self.given,
                wanted: self.wanted,
            },
            input: &notes_in,
            style,
        };
        let mut notes = self.accompanist.frame(&moment, rng)?;
        notes.sort_by_key(|n| (n.note.onset, n.role, n.note.pitch));
        Ok(notes
            .into_iter()
            .map(|mut n| {
                let tick = start + u64::from(n.note.onset);
                n.note.onset = 0;
                TimedNote { tick, note: n }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::follow::BAR;
    use crate::midi::Note;
    use crate::parts::mode::{Live, Loop};
    use crate::parts::Role;
    use rand::SeedableRng;
    use std::sync::{Arc, Mutex};

    /// Writes down what it is asked and plays the input's pitch an octave down.
    struct Echo(Arc<Mutex<Vec<(u64, Setup)>>>);

    impl Accompanist for Echo {
        fn frame_ticks(&self) -> u32 {
            48
        }

        fn leads(&self) -> &[i32] {
            &[-4, -2, 0, 8]
        }

        fn restart(&mut self) {}

        fn frame(&mut self, moment: &Moment, _rng: &mut StdRng) -> Result<Vec<RoleNote>> {
            self.0.lock().unwrap().push((moment.frame, moment.setup));
            let input = (moment.input)(moment.frame as i64 + i64::from(moment.setup.lead));
            let low = |n: RoleNote| RoleNote {
                role: Role::Bass,
                note: Note {
                    pitch: n.note.pitch - 12,
                    ..n.note
                },
            };
            Ok(input.into_iter().map(low).collect())
        }
    }

    const STYLE: Style = Style {
        sampling: SamplingOptions {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
        },
        density: 0.0,
    };

    fn play(mode: Box<dyn InputMode>, bars: u64) -> (Vec<TimedNote>, Vec<(u64, Setup)>) {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let melody = RoleSet::of([Role::Melody]);
        let echo = Box::new(Echo(asked.clone()));
        let mut band = Band::new(echo, mode, melody, RoleSet::of(Role::ALL));
        let mut input = InputHistory::new();
        let mut rng = StdRng::seed_from_u64(1);
        let mut notes = Vec::new();
        while band.tick() < bars * BAR {
            let heard = band.tick().saturating_sub(67);
            // One note a bar, a semitone higher each time.
            if heard % BAR < 48
                && input
                    .between(heard / BAR * BAR, heard + 1, heard)
                    .is_empty()
            {
                let bar = heard / BAR;
                input.note_on(bar * BAR, 60 + bar as u8, 90);
                input.note_off(bar * BAR + 40, 60 + bar as u8);
            }
            notes.extend(band.next(&input, heard, 67, STYLE, &mut rng).unwrap());
        }
        let asked = asked.lock().unwrap().clone();
        (notes, asked)
    }

    #[test]
    fn live_gets_a_lead_it_can_use_and_never_the_input_role() {
        let (notes, asked) = play(Box::new(Live), 4);
        // -3 is possible, and the nearest one this accompanist knows is -4.
        assert!(asked.iter().all(|(_, setup)| setup.lead == -4));
        assert!(!asked[0].1.wanted.contains(Role::Melody));
        assert_eq!(notes[0].tick, 4 * 48);
        assert_eq!(notes[1].tick, BAR + 4 * 48);
    }

    #[test]
    fn a_loop_listens_once_and_then_knows_a_bar_ahead() {
        let (notes, asked) = play(Box::new(Loop { bars: 2 }), 4);
        assert_eq!(asked[0].0, 16, "silent the first time through");
        assert!(asked.iter().all(|(_, setup)| setup.lead == 8));
        // Eight frames before the loop's second bar comes round again.
        assert_eq!((notes[0].tick, notes[0].note.note.pitch), (2 * BAR, 49));
    }
}
