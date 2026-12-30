//! The trained accompanist: a model in the `frames` codec.

use anyhow::{Context, Result};
use rand::rngs::StdRng;

use super::accompany::{Accompanist, Moment};
use super::RoleNote;
use crate::codec::{Codec, CodecSpec, FramesCodec, Grammar, Setup, BOS_ID, EOS_ID};
use crate::nn::embedded::EmbeddedModel;
use crate::runtime::sample_masked;

/// A frame is cut off after this many notes, so that a model that never ends it
/// can't hold up the audio.
const MAX_NOTES: usize = 24;

/// How much a density of 1 weighs against ending a frame.
const DENSITY_BIAS: f32 = 2.0;

pub struct ModelAccompanist {
    model: EmbeddedModel,
    codec: FramesCodec,
    grammar: Box<dyn Grammar>,
    /// Stream frames fed so far, and the setup they were for.
    fed: usize,
    setup: Option<Setup>,
    logits: Vec<f32>,
}

impl ModelAccompanist {
    pub fn new(mut model: EmbeddedModel) -> Result<Self> {
        let CodecSpec::Frames(spec) = model.config().codec.clone() else {
            anyhow::bail!("an accompanist needs a model in the frames format");
        };
        model.incremental().context("this core can't play live")?;
        let codec = FramesCodec::new(spec)?;
        Ok(Self {
            grammar: codec.grammar(),
            codec,
            model,
            fed: 0,
            setup: None,
            logits: Vec::new(),
        })
    }

    fn push(&mut self, token: usize) -> Result<()> {
        self.grammar.push(token);
        let model = self.model.incremental().expect("checked in new");
        self.logits = model.push(token)?;
        Ok(())
    }

    /// Feed the next stream frame up to where made-up notes go.
    fn open(&mut self, setup: &Setup, given: &[RoleNote]) -> Result<()> {
        for token in self.codec.open_frame(self.fed, setup, given) {
            self.push(token)?;
        }
        self.fed += 1;
        Ok(())
    }
}

impl Accompanist for ModelAccompanist {
    fn frame_ticks(&self) -> u32 {
        self.codec.frames_spec().frame_ticks
    }

    fn leads(&self) -> &[i32] {
        &self.codec.frames_spec().leads
    }

    fn restart(&mut self) {
        self.setup = None;
    }

    fn frame(&mut self, moment: &Moment, rng: &mut StdRng) -> Result<Vec<RoleNote>> {
        let setup = moment.setup;
        let lead = i64::from(setup.lead);
        let frame = moment.frame as i64;
        if self.setup != Some(setup) {
            // A stream starts at a bar, so show the input from there, and before
            // it the count-in.
            self.codec.check(&setup)?;
            self.setup = Some(setup);
            self.fed = 0;
            self.model.incremental().expect("checked in new").reset();
            self.push(BOS_ID)?;
            let bar = frame - frame % self.codec.frames_spec().frames_per_bar() as i64;
            for earlier in bar - setup.count_in() as i64..frame {
                self.open(&setup, &(moment.input)(earlier + lead))?;
            }
        }
        self.open(&setup, &(moment.input)(frame + lead))?;

        let mut decoder = self.codec.role_decoder();
        // Only for the slot within this frame.
        for token in self.codec.open_frame(setup.count_in(), &setup, &[]) {
            decoder.push_role(token);
        }
        // Repetition is what accompaniments do, and the structure tokens repeat in
        // every frame, so there is no repetition penalty.
        let counts = vec![0; self.codec.vocab().len()];
        let mut notes = Vec::new();
        while notes.len() < MAX_NOTES {
            for (id, logit) in self.logits.iter_mut().enumerate() {
                if self.codec.ends_frame(id) {
                    *logit -= moment.style.density * DENSITY_BIAS;
                }
            }
            let grammar = &self.grammar;
            let allowed = |id: usize| id != EOS_ID && grammar.allowed(id);
            let sampling = moment.style.sampling;
            let Some(token) = sample_masked(rng, &self.logits, allowed, &counts, sampling) else {
                break;
            };
            if self.codec.ends_frame(token) {
                break; // the next frame's opening feeds it
            }
            if let Some((tick, mut note)) = decoder.push_role(token) {
                note.note.onset = tick as u32 % self.codec.frames_spec().frame_ticks;
                notes.push(note);
            }
            self.push(token)?;
        }
        Ok(notes)
    }
}

#[cfg(all(test, feature = "candle"))]
mod tests {
    use super::*;
    use crate::codec::FramesSpec;
    use crate::midi::Note;
    use crate::model::ModelConfig;
    use crate::nn::candle::CandleGpt;
    use crate::nn::candle_train::CandleTrainable;
    use crate::parts::accompany::Style;
    use crate::parts::{Role, RoleSet};
    use crate::runtime::SamplingOptions;
    use rand::SeedableRng;

    fn untrained() -> ModelAccompanist {
        let config = ModelConfig {
            embedding_degree: 16,
            num_tokens: 64,
            num_layers: 1,
            num_heads: 2,
            head_size: 8,
            ..ModelConfig::for_codec(CodecSpec::Frames(FramesSpec::band())).unwrap()
        };
        let dir = std::env::temp_dir().join(format!("sp-midi-band-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        let model = CandleGpt::create(&config, &candle_core::Device::Cpu).unwrap();
        model.save(&path).unwrap();
        let config = std::fs::read_to_string(path.with_extension("json")).unwrap();
        let model = EmbeddedModel::from_bytes(&std::fs::read(&path).unwrap(), &config).unwrap();
        std::fs::remove_dir_all(dir).ok();
        ModelAccompanist::new(model).unwrap()
    }

    /// Even from random weights: only wanted roles, inside the frame, and a stream
    /// that starts in the middle of a bar opens at the bar.
    #[test]
    fn plays_the_wanted_roles_within_the_frame() {
        let mut accompanist = untrained();
        let mut rng = StdRng::seed_from_u64(3);
        let note = Note {
            onset: 0,
            pitch: 72,
            duration: 48,
            velocity: 90,
        };
        let role = Role::Melody;
        let input = |frame: i64| match frame % 2 {
            0 => vec![RoleNote { role, note }],
            _ => Vec::new(),
        };
        let mut heard = 0;
        for lead in [-3, 8] {
            for frame in 5..60 {
                let moment = Moment {
                    frame,
                    setup: Setup {
                        lead,
                        given: RoleSet::of([Role::Melody]),
                        wanted: RoleSet::of([Role::Bass]),
                    },
                    input: &input,
                    style: Style {
                        sampling: SamplingOptions::default(),
                        density: 0.0,
                    },
                };
                let notes = accompanist.frame(&moment, &mut rng).unwrap();
                assert!(notes
                    .iter()
                    .all(|n| n.role == Role::Bass && n.note.onset < 48));
                heard += notes.len();
            }
            assert_eq!(accompanist.fed, 60 + lead.max(0) as usize);
        }
        assert!(heard > 0);
    }
}
