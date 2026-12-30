//! Accompany: the plugin's side of `sp_midi::parts`. The parameters pick an input
//! mode and the roles; [`Companion`] keeps the band going on the
//! generator's timeline.
//!
//! To add a way of playing, implement `parts::mode::InputMode` and give it an entry
//! in [`AccompanyMode`]; for an accompanist, implement
//! `parts::accompany::Accompanist` and make it in [`accompanist`].

use crate::{Choice, ModelChoice, PartChoice};
use nice_plug::prelude::Enum;
use rand::rngs::StdRng;
use sp_midi::follow::{InputHistory, BAR};
use sp_midi::parts::accompany::{Accompanist, Band, Style, TimedNote};
use sp_midi::parts::harmony::HarmonyFollow;
use sp_midi::parts::mode::{InputMode, Live, Loop};
use sp_midi::parts::{Role, RoleSet};

#[derive(Enum, Debug, PartialEq, Eq, Clone, Copy)]
pub enum AccompanyMode {
    #[id = "off"]
    #[name = "Off"]
    Off,
    #[id = "live"]
    #[name = "Live"]
    Live,
    #[id = "loop"]
    #[name = "Loop"]
    Loop,
}

#[derive(Enum, Debug, PartialEq, Eq, Clone, Copy)]
pub enum InputRole {
    #[id = "melody"]
    #[name = "Melody"]
    Melody,
    #[id = "bass"]
    #[name = "Bass"]
    Bass,
    #[id = "chords"]
    #[name = "Chords"]
    Chords,
}

impl AccompanyMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::Live, Self::Loop];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Live => "Live",
            Self::Loop => "Loop",
        }
    }
}

/// The rules, on the melodic model the Model menu picks. A trained accompanist,
/// `parts::model::ModelAccompanist`, fitted songs less well (docs/accompany.md). To
/// offer one, add its choice to [`Setting`] and make it here.
fn accompanist(setting: &Setting) -> Box<dyn Accompanist> {
    let choice = Choice {
        part: PartChoice::Melodic,
        model: setting.model,
    };
    Box::new(HarmonyFollow::new(Box::new(move || choice.load())))
}

impl InputRole {
    pub const ALL: [Self; 3] = [Self::Melody, Self::Bass, Self::Chords];

    pub fn label(self) -> &'static str {
        match self {
            Self::Melody => "Melody",
            Self::Bass => "Bass",
            Self::Chords => "Chords",
        }
    }

    fn role(self) -> Role {
        match self {
            Self::Melody => Role::Melody,
            Self::Bass => Role::Bass,
            Self::Chords => Role::Chords,
        }
    }
}

/// Everything that needs a new band when it changes.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Setting {
    pub mode: AccompanyMode,
    pub loop_bars: u32,
    /// The melodic model that plays.
    pub model: ModelChoice,
    pub input: InputRole,
    /// Bass, chords and melody.
    pub add: [bool; 3],
}

impl Setting {
    fn input_mode(&self) -> Option<Box<dyn InputMode>> {
        match self.mode {
            AccompanyMode::Off => None,
            AccompanyMode::Live => Some(Box::new(Live)),
            AccompanyMode::Loop => Some(Box::new(Loop {
                bars: self.loop_bars,
            })),
        }
    }

    /// Bars after which the transport can jump back without the band noticing.
    pub fn period(&self) -> Option<u32> {
        match self.mode {
            AccompanyMode::Off => None,
            AccompanyMode::Live => Some(1),
            AccompanyMode::Loop => Some(self.loop_bars.max(1)),
        }
    }
}

/// How far a transport jump of `jump` beats moves the song, if the band can play
/// straight through it: a whole number of `period` bars, give or take `slack`
/// beats for hosts that only report the position once a block.
pub fn seamless_jump(jump: f64, period: u32, slack: f64) -> Option<f64> {
    let unit = f64::from(period) * 4.0;
    let whole = (jump / unit).round() * unit;
    (whole != 0.0 && (jump - whole).abs() <= slack + 0.02).then_some(whole)
}

/// The band at work. Its own timeline only ever goes forward, through restarts of
/// the generator, so a loop heard before the transport stopped is still there.
pub struct Companion {
    setting: Setting,
    band: Band,
    input: InputHistory,
    /// Where the generator's tick 0 is on the band's timeline.
    offset: u64,
}

impl Companion {
    /// `None` when Accompany is off.
    pub fn new(setting: Setting) -> anyhow::Result<Option<Self>> {
        let Some(mode) = setting.input_mode() else {
            return Ok(None);
        };
        let roles = [Role::Bass, Role::Chords, Role::Melody];
        let added = roles.into_iter().zip(setting.add);
        let wanted = RoleSet::of(added.filter_map(|(role, on)| on.then_some(role)));
        let given = RoleSet::of([setting.input.role()]);
        Ok(Some(Self {
            band: Band::new(accompanist(&setting), mode, given, wanted),
            setting,
            input: InputHistory::new(),
            offset: 0,
        }))
    }

    /// The generator starts again from tick 0, `song_bar` bars into the song.
    pub fn restart(&mut self, song_bar: u64) {
        let now = self.band.tick();
        self.input.release_all(now);
        // Keep the place in the loop: the next bar like it, counting this one.
        let period = u64::from(self.setting.period().unwrap_or(1));
        let bar = (now + BAR / 8) / BAR;
        let ahead = (song_bar % period + period - bar % period) % period;
        self.offset = (bar + ahead) * BAR;
        self.band.restart(self.offset);
    }

    pub fn note(&mut self, tick: u64, key: u8, velocity: u8) {
        let tick = self.offset + tick;
        if velocity > 0 {
            self.input.note_on(tick, key, velocity);
        } else {
            self.input.note_off(tick, key);
        }
    }

    /// Everything before this tick of the generator has been made up.
    pub fn tick(&self) -> u64 {
        self.band.tick() - self.offset
    }

    pub fn is_playing(&self) -> bool {
        self.band.is_playing()
    }

    /// The next half beat, on the generator's timeline.
    pub fn next(
        &mut self,
        heard: u64,
        lookahead: u64,
        style: Style,
        rng: &mut StdRng,
    ) -> anyhow::Result<Vec<TimedNote>> {
        let heard = self.offset + heard;
        let keep = BAR * (2 * u64::from(self.setting.loop_bars) + 8);
        self.input.forget_before(heard.saturating_sub(keep));
        let mut notes = self.band.next(&self.input, heard, lookahead, style, rng)?;
        for note in &mut notes {
            note.tick -= self.offset;
        }
        Ok(notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use sp_midi::runtime::SamplingOptions;

    const LOOP: Setting = Setting {
        mode: AccompanyMode::Loop,
        loop_bars: 2,
        model: ModelChoice::Lstm,
        input: InputRole::Melody,
        add: [true; 3],
    };

    /// Play `bars` with a C major line as input, and count the notes made.
    fn play(companion: &mut Companion, bars: u64) -> usize {
        let mut rng = StdRng::seed_from_u64(1);
        let style = Style {
            sampling: SamplingOptions::default(),
            density: 0.0,
        };
        let mut count = 0;
        while companion.tick() < bars * BAR {
            let tick = companion.tick();
            let heard = tick.saturating_sub(67);
            for note in companion.next(heard, 67, style, &mut rng).unwrap() {
                assert!((tick..tick + 48).contains(&note.tick));
                count += 1;
            }
            if heard % 96 < 48 {
                companion.note(
                    heard / 96 * 96,
                    72 + [0, 4, 7, 4][heard as usize / 96 % 4],
                    90,
                );
            }
        }
        count
    }

    #[test]
    fn a_loop_survives_the_transport_going_back() {
        for model in ModelChoice::ALL {
            loop_twice(Setting { model, ..LOOP });
        }
    }

    fn loop_twice(setting: Setting) {
        let mut companion = Companion::new(setting).unwrap().unwrap();
        companion.restart(0);
        assert_eq!(play(&mut companion, 2), 0, "listening first");
        companion.restart(0);
        assert!(companion.offset.is_multiple_of(2 * BAR));
        assert!(play(&mut companion, 2) > 0, "it has heard this loop");
    }

    #[test]
    fn a_restart_keeps_the_place_in_the_loop() {
        let mut companion = Companion::new(LOOP).unwrap().unwrap();
        companion.restart(5);
        assert_eq!(companion.offset / BAR % 2, 1);
        play(&mut companion, 1);
        companion.restart(3);
        assert_eq!(companion.offset / BAR % 2, 1);
    }

    #[test]
    fn whole_loops_can_be_jumped() {
        assert_eq!(seamless_jump(-16.0, 4, 0.02), Some(-16.0));
        assert_eq!(seamless_jump(-15.99, 4, 0.02), Some(-16.0));
        assert_eq!(seamless_jump(-8.0, 4, 0.02), None);
        assert_eq!(seamless_jump(-8.0, 1, 0.02), Some(-8.0));
        assert_eq!(seamless_jump(0.01, 1, 0.02), None);
    }

    #[test]
    fn off_has_no_band() {
        let off = Setting {
            mode: AccompanyMode::Off,
            ..LOOP
        };
        assert!(Companion::new(off).unwrap().is_none());
    }
}
