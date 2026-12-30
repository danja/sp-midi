//! Self-contained sp-midi instrument: an embedded checkpoint generates notes on
//! a background thread and the audio callback emits them sample-accurately.
//! The Model menu picks the checkpoint: the femtoGPT transformer or the LSTM.
//!
//! The model is built *inside* the worker thread because femtoGPT's `CpuGraph`
//! contains non-`Send` function objects. Only the lock-free event ring and a few
//! atomics cross the thread boundary, so `process()` never allocates or blocks.

use accompany::{AccompanyMode, Companion, InputRole};
use egui::{Align2, Color32, FontId, Margin, RichText, Sense, Vec2};
use nice_plug::context::gui::{GuiContext, ParamSetter};
use nice_plug::context::PluginApi;
use nice_plug::editor::dpi::LogicalSize;
use nice_plug::midi::{Channel, Key, VoiceID};
use nice_plug::prelude::*;
use nice_plug_egui::{
    create_egui_editor, widgets, EguiEditor, EguiEditorState, EguiNiceSettings, NiceEguiApp,
    RepaintNotifier,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::follow::{input_prompt, InputHistory, BAR};
use sp_midi::nn::embedded::{Carry, EmbeddedModel};
use sp_midi::parts::accompany::Style;
use sp_midi::play::{PlayDecoder, PlayFormat};
use sp_midi::runtime::{MusicEvent, MusicEventKind, SamplingOptions};
use sp_midi::tokens::{BOS_ID, EOS_ID, VOCAB_SIZE};
use std::cell::UnsafeCell;
use std::cell::{Cell, RefCell};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// A checkpoint and its config from `assets/`. They are checked into the
/// plugin crate, so it builds even though `data/` is gitignored. Copy one from
/// a `sp-midi train --core lstm` or `--core candle` run with:
///   cp <run>/model.safetensors plugin/sp-midi-vst3/assets/<name>.safetensors
///   cp <run>/model.json plugin/sp-midi-vst3/assets/<name>.json
macro_rules! asset {
    ($name:literal) => {
        (
            include_bytes!(concat!("../assets/", $name, ".safetensors")) as &[u8],
            include_str!(concat!("../assets/", $name, ".json")),
        )
    };
}

mod accompany;

/// What the embedded checkpoint was trained on.
#[derive(Enum, Debug, PartialEq, Eq, Clone, Copy)]
enum PartChoice {
    #[id = "drums"]
    #[name = "Drums"]
    Drums,
    #[id = "melodic"]
    #[name = "Melodic"]
    Melodic,
    /// Trained on MAESTRO, so these weights are CC BY-NC-SA 4.0 (README.md).
    #[id = "piano"]
    #[name = "Piano"]
    Piano,
}

/// Which kind of model generates.
#[derive(Enum, Debug, PartialEq, Eq, Clone, Copy)]
enum ModelChoice {
    #[id = "transformer"]
    #[name = "Transformer"]
    Transformer,
    #[id = "lstm"]
    #[name = "LSTM"]
    Lstm,
}

impl PartChoice {
    const ALL: [PartChoice; 3] = [PartChoice::Drums, PartChoice::Melodic, PartChoice::Piano];

    fn label(self) -> &'static str {
        match self {
            PartChoice::Drums => "Drums",
            PartChoice::Melodic => "Melodic",
            PartChoice::Piano => "Piano",
        }
    }
}

impl ModelChoice {
    const ALL: [ModelChoice; 2] = [ModelChoice::Transformer, ModelChoice::Lstm];

    fn label(self) -> &'static str {
        match self {
            ModelChoice::Transformer => "Transformer",
            ModelChoice::Lstm => "LSTM",
        }
    }
}

/// Part and model together pick one embedded checkpoint. Its config names the
/// token format, which `PlayFormat` handles.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Choice {
    part: PartChoice,
    model: ModelChoice,
}

impl Choice {
    fn of(params: &PluginParams) -> Self {
        Self {
            part: params.part.value(),
            model: params.model.value(),
        }
    }

    fn label(self) -> String {
        format!("{} {}", self.part.label(), self.model.label())
    }

    fn load(self) -> anyhow::Result<EmbeddedModel> {
        let (weights, config) = match (self.part, self.model) {
            (PartChoice::Drums, ModelChoice::Lstm) => asset!("lstm"),
            (PartChoice::Drums, ModelChoice::Transformer) => asset!("transformer"),
            (PartChoice::Melodic, ModelChoice::Lstm) => asset!("melodic-lstm"),
            (PartChoice::Melodic, ModelChoice::Transformer) => asset!("melodic-transformer"),
            (PartChoice::Piano, ModelChoice::Lstm) => asset!("piano-lstm"),
            (PartChoice::Piano, ModelChoice::Transformer) => asset!("piano-transformer"),
        };
        EmbeddedModel::from_bytes(weights, config)
    }

    fn load_with_format(self) -> anyhow::Result<(EmbeddedModel, PlayFormat)> {
        let model = self.load()?;
        let format = PlayFormat::new(&model.config().codec)?;
        Ok((model, format))
    }
}

const TICKS_PER_QUARTER: f64 = 96.0;
const CHUNK_TOKENS_DEFAULT: usize = 64;
const RING_CAPACITY: usize = 4096;
const INPUT_CAPACITY: usize = 512;
/// Incoming notes kept from one process call for Follow Input; more are dropped.
const INPUT_PER_BLOCK: usize = 128;
const MAX_VOICES: usize = 4;
const NO_TRIGGER: u8 = u8::MAX;
/// Longest a process call waits for the generator when the host has said it is
/// rendering offline.
const RENDER_WAIT: Duration = Duration::from_secs(10);
/// Longest wait when a render is only guessed from the block timing. Live
/// playback computed ahead in bursts looks the same, so this stays short. Notes
/// that miss it play at the start of a later block.
const BURST_WAIT: Duration = Duration::from_millis(50);

fn store_f64(atom: &AtomicU64, value: f64) {
    atom.store(value.to_bits(), Ordering::SeqCst);
}

fn load_f64(atom: &AtomicU64) -> f64 {
    f64::from_bits(atom.load(Ordering::SeqCst))
}

/// Param values are 1-based like MIDI channel labels; MIDI events are 0-based.
fn channel_number(param_value: i32) -> u8 {
    (param_value.clamp(1, 16) - 1) as u8
}

fn channel_matches(event: Channel, selected: u8) -> bool {
    // A wildcard from the host means "unspecified", so let it through.
    event.number().is_none_or(|number| number == selected)
}

/// A host advancing its position while stopped is rendering, so generation must
/// continue even though the transport's playing flag is unset.
fn generation_active(playing: bool, offline: bool) -> bool {
    playing || offline
}

/// Absolute sample for a stream tick on the current sample timeline.
///
/// `origin_tick` is normally zero, but an offline render keeps the generator's
/// tick timeline while restarting the audible sample timeline at frame 0.
fn tick_sample(origin_sample: i64, origin_tick: u64, tick: u64, samples_per_tick: f64) -> u64 {
    if origin_sample < 0 {
        return 0;
    }
    (origin_sample as f64 + tick.saturating_sub(origin_tick) as f64 * samples_per_tick)
        .max(0.0)
        .round() as u64
}

/// Tick currently reached at `sample` on the stream's sample timeline.
fn playhead_tick(sample: u64, anchor_samples: i64, samples_per_tick: f64) -> u64 {
    if anchor_samples < 0 || samples_per_tick <= 0.0 {
        return 0;
    }
    ((sample as f64 - anchor_samples as f64) / samples_per_tick)
        .max(0.0)
        .round() as u64
}

const MIN_WINDOW_SIZE: LogicalSize<f32> = LogicalSize::new(1180.0, 560.0);
const INITIAL_ZOOM_FACTOR: f32 = 1.0;
const RESIZE_HINT: ResizeHint = ResizeHint::resizable().with_min_logical_size(MIN_WINDOW_SIZE);

const BG: Color32 = Color32::from_rgb(14, 17, 26);
const PANEL: Color32 = Color32::from_rgb(25, 30, 44);
const PANEL_HOVER: Color32 = Color32::from_rgb(33, 40, 58);
const TEXT: Color32 = Color32::from_rgb(232, 238, 250);
const MUTED: Color32 = Color32::from_rgb(142, 154, 180);
const ACCENT: Color32 = Color32::from_rgb(94, 234, 212);
const ACCENT_DIM: Color32 = Color32::from_rgb(39, 104, 100);
const MAGENTA: Color32 = Color32::from_rgb(236, 118, 196);

#[derive(Clone, Copy, Debug)]
enum RingEventKind {
    NoteOn { key: u8, velocity: f32, voice: i32 },
    NoteOff { key: u8, voice: i32 },
    Restart,
}

#[derive(Clone, Copy, Debug)]
struct RingEvent {
    stream_id: u32,
    tick: u64,
    /// Which stacked voice produced the event; also selects its MIDI channel.
    voice: u8,
    kind: RingEventKind,
}

/// A note played into the plugin. `velocity` 0 is a note-off.
#[derive(Clone, Copy, Debug)]
struct InputEvent {
    /// The session (`Shared::generation`) whose tick timeline `tick` is on.
    generation: u64,
    tick: u64,
    key: u8,
    velocity: u8,
}

/// An event decoded during one inference chunk, before it is ordered and queued.
#[derive(Clone, Copy, Debug)]
struct PendingEvent {
    stream_id: u32,
    tick: u64,
    voice: u8,
    kind: RingEventKind,
}

/// A single-producer/single-consumer ring with monotonic sequence numbers. The
/// worker may push while the audio callback peeks or pops; no locks or heap
/// operations are involved.
struct Ring<T: Copy, const N: usize> {
    slots: UnsafeCell<[MaybeUninit<T>; N]>,
    head: AtomicU64,
    tail: AtomicU64,
}

// Safety: only the worker touches `tail` and only the audio callback touches
// `head`; accesses to the slots are ordered by the head/tail atomics.
unsafe impl<T: Copy + Send, const N: usize> Send for Ring<T, N> {}
unsafe impl<T: Copy + Send, const N: usize> Sync for Ring<T, N> {}

/// Generated notes, worker to audio thread.
type EventRing = Ring<RingEvent, RING_CAPACITY>;

/// Notes played into the plugin, audio thread to worker, for Follow Input.
type InputRing = Ring<InputEvent, INPUT_CAPACITY>;

impl<T: Copy, const N: usize> Ring<T, N> {
    fn new() -> Self {
        Self {
            slots: UnsafeCell::new([const { MaybeUninit::uninit() }; N]),
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
        }
    }

    fn clear(&self) {
        self.head.store(0, Ordering::SeqCst);
        self.tail.store(0, Ordering::SeqCst);
    }

    #[cfg(test)]
    fn len(&self) -> u64 {
        self.tail.load(Ordering::Acquire) - self.head.load(Ordering::Acquire)
    }

    fn push(&self, event: T) -> bool {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail - self.head.load(Ordering::Acquire) >= N as u64 {
            return false;
        }
        // Safety: the slot at `tail % CAP` is currently unused.
        unsafe {
            (*self.slots.get())[(tail % N as u64) as usize].write(event);
        }
        self.tail.store(tail + 1, Ordering::Release);
        true
    }

    fn peek(&self) -> Option<T> {
        let head = self.head.load(Ordering::Relaxed);
        if head == self.tail.load(Ordering::Acquire) {
            return None;
        }
        // Safety: the slot is initialized before `tail` was released.
        Some(unsafe { (*self.slots.get())[(head % N as u64) as usize].assume_init_read() })
    }

    fn pop(&self) -> Option<T> {
        let event = self.peek()?;
        self.head
            .store(self.head.load(Ordering::Relaxed) + 1, Ordering::Release);
        Some(event)
    }
}

struct Shared {
    ring: EventRing,
    /// Notes played in, stamped with the stream tick they were heard at.
    input: InputRing,
    /// Stream tick the audio thread has heard input up to, and the session
    /// (`generation`) those ticks belong to. -1 before the first block.
    heard_tick: AtomicI64,
    heard_generation: AtomicU64,
    /// The last chunk's prompt came from the input (Follow Input).
    following: AtomicBool,
    /// Samples since activation, published by the audio callback.
    playhead: AtomicU64,
    /// Audio sample corresponding to tick zero of the current stream (-1 unset).
    origin: AtomicI64,
    /// Incremented by NoteOn from the host to restart generation.
    control: AtomicU64,
    /// Incremented whenever the worker actually starts a new stream. The worker
    /// uses this to abandon an in-flight inference chunk after a retrigger.
    generation: AtomicU64,
    /// Last host note used as a prompt seed (`NO_TRIGGER` when none).
    trigger_pitch: AtomicU8,
    trigger_velocity: AtomicU8,
    /// Diagnostics for the editor's status strip. Reset at activation, not at
    /// deactivation, so a completed render's numbers remain visible.
    triggers: AtomicU64,
    notes_out: AtomicU64,
    host_notes: AtomicU64,
    send_errors: AtomicU64,
    /// Stream ID currently expected by the audio callback.
    active_stream: AtomicU32,
    /// Number of active stacked voices.
    voice_count: AtomicU8,
    /// Host transport state published by the audio callback. `sync_active` is
    /// false for free-running mode and for hosts without usable BBT info.
    playing: AtomicBool,
    sync_active: AtomicBool,
    /// Offline render inferred from a stopped transport advancing for this
    /// block. Only then may process() block while the worker catches up.
    offline: AtomicBool,
    /// Tick through which all ring events have been generated and published.
    /// `-1` means no chunk has been published for the current session yet.
    generated_through: AtomicI64,
    /// Tick the audio thread needs from the worker for the current block,
    /// including lookahead. The worker generates to this target instead of
    /// pacing individual events against a wall clock.
    target_tick: AtomicI64,
    /// Sample corresponding to tick zero of the current stream. Using samples
    /// instead of per-block BBT makes timing work when a host renders with the
    /// transport stopped and only advances `pos_samples`.
    anchor_samples: AtomicI64,
    /// f64 values stored as bits so no atomics need to be allocated on the
    /// audio thread.
    tempo: AtomicU64,
    pos_beats: AtomicU64,
    bar_start_beats: AtomicU64,
    pos_samples: AtomicI64,
    /// Incremented on transport start, loop, and locate so the worker can start
    /// a fresh stream aligned to the new BBT position.
    transport_revision: AtomicU64,
    stop: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        let shared = Self {
            ring: EventRing::new(),
            input: InputRing::new(),
            heard_tick: AtomicI64::new(-1),
            heard_generation: AtomicU64::new(0),
            following: AtomicBool::new(false),
            playhead: AtomicU64::new(0),
            origin: AtomicI64::new(-1),
            control: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            trigger_pitch: AtomicU8::new(NO_TRIGGER),
            trigger_velocity: AtomicU8::new(0),
            triggers: AtomicU64::new(0),
            notes_out: AtomicU64::new(0),
            host_notes: AtomicU64::new(0),
            send_errors: AtomicU64::new(0),
            active_stream: AtomicU32::new(0),
            voice_count: AtomicU8::new(1),
            playing: AtomicBool::new(false),
            sync_active: AtomicBool::new(false),
            offline: AtomicBool::new(false),
            generated_through: AtomicI64::new(-1),
            target_tick: AtomicI64::new(-1),
            anchor_samples: AtomicI64::new(-1),
            tempo: AtomicU64::new(0.0f64.to_bits()),
            pos_beats: AtomicU64::new(0.0f64.to_bits()),
            bar_start_beats: AtomicU64::new(0.0f64.to_bits()),
            pos_samples: AtomicI64::new(0),
            transport_revision: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        };
        shared.reset();
        shared.reset_diagnostics();
        shared
    }

    fn reset(&self) {
        self.ring.clear();
        self.input.clear();
        self.heard_tick.store(-1, Ordering::SeqCst);
        self.heard_generation.store(0, Ordering::SeqCst);
        self.following.store(false, Ordering::SeqCst);
        self.playhead.store(0, Ordering::SeqCst);
        self.origin.store(-1, Ordering::SeqCst);
        self.control.store(0, Ordering::SeqCst);
        self.generation.store(0, Ordering::SeqCst);
        self.trigger_pitch.store(NO_TRIGGER, Ordering::SeqCst);
        self.trigger_velocity.store(0, Ordering::SeqCst);
        self.active_stream.store(0, Ordering::SeqCst);
        self.voice_count.store(1, Ordering::SeqCst);
        self.playing.store(false, Ordering::SeqCst);
        self.sync_active.store(false, Ordering::SeqCst);
        self.offline.store(false, Ordering::SeqCst);
        self.generated_through.store(-1, Ordering::SeqCst);
        self.target_tick.store(-1, Ordering::SeqCst);
        self.anchor_samples.store(-1, Ordering::SeqCst);
        self.tempo.store(120.0f64.to_bits(), Ordering::SeqCst);
        self.pos_beats.store(0.0f64.to_bits(), Ordering::SeqCst);
        self.bar_start_beats
            .store(0.0f64.to_bits(), Ordering::SeqCst);
        self.pos_samples.store(0, Ordering::SeqCst);
        self.transport_revision.store(0, Ordering::SeqCst);
        self.stop.store(false, Ordering::SeqCst);
    }

    /// Called once when the plugin instance is created. Activation and
    /// deactivation must not clear these counters: hosts often cycle activation
    /// around an offline render, which would erase the evidence.
    fn reset_diagnostics(&self) {
        self.triggers.store(0, Ordering::SeqCst);
        self.notes_out.store(0, Ordering::SeqCst);
        self.host_notes.store(0, Ordering::SeqCst);
        self.send_errors.store(0, Ordering::SeqCst);
    }

    /// Queue a host note as the next prompt seed. The audio callback calls this
    /// only when MIDI triggering is enabled and the note passes the gate. This
    /// deliberately does not invalidate the current stream: queued notes stay
    /// valid and the seed is applied at the next chunk boundary.
    fn trigger(&self, key: u8, velocity: f32) {
        self.trigger_pitch.store(key.min(127), Ordering::SeqCst);
        self.trigger_velocity.store(
            (velocity.clamp(0.0, 1.0) * 127.0).round() as u8,
            Ordering::SeqCst,
        );
        self.triggers.fetch_add(1, Ordering::Relaxed);
        self.control.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Params)]
struct PluginParams {
    #[id = "model"]
    model: EnumParam<ModelChoice>,
    #[id = "part"]
    part: EnumParam<PartChoice>,
    #[id = "transport_sync"]
    transport_sync: BoolParam,
    #[id = "tempo"]
    tempo: FloatParam,
    #[id = "temperature"]
    temperature: FloatParam,
    #[id = "top_k"]
    top_k: IntParam,
    #[id = "top_p"]
    top_p: FloatParam,
    #[id = "repetition_penalty"]
    repetition_penalty: FloatParam,
    #[id = "midi_trigger"]
    midi_trigger: BoolParam,
    #[id = "midi_thru"]
    midi_thru: BoolParam,
    /// Use the last bars played in as the prompt, so the output carries on in
    /// their style. Off keeps the one-note trigger.
    #[id = "follow_input"]
    follow_input: BoolParam,
    #[id = "follow_bars"]
    follow_bars: IntParam,
    #[id = "input_channel"]
    input_channel: IntParam,
    #[id = "output_channel"]
    output_channel: IntParam,
    #[id = "voice_stack"]
    voice_stack: IntParam,
    #[id = "self_feedback"]
    self_feedback: BoolParam,
    /// Keep each voice's model state from chunk to chunk instead of
    /// replaying the context (`sp_midi::nn::embedded::Carry`). Off replays,
    /// as before.
    #[id = "keep_state"]
    keep_state: BoolParam,
    #[id = "velocity"]
    velocity: FloatParam,
    /// Play the velocities the model picks, scaled by `velocity`. Off sends
    /// every note at `velocity`, as before.
    #[id = "model_velocity"]
    model_velocity: BoolParam,
    #[id = "density"]
    density: FloatParam,
    #[id = "velocity_gate"]
    velocity_gate: IntParam,
    #[id = "chunk_size"]
    chunk_size: IntParam,
    #[id = "lookahead"]
    lookahead: FloatParam,
    #[id = "seed"]
    seed: IntParam,
    /// Play the other parts to what comes in, in place of the voices.
    #[id = "accompany"]
    accompany: EnumParam<AccompanyMode>,
    #[id = "loop_bars"]
    loop_bars: IntParam,
    #[id = "input_role"]
    input_role: EnumParam<InputRole>,
    #[id = "add_bass"]
    add_bass: BoolParam,
    #[id = "add_chords"]
    add_chords: BoolParam,
    #[id = "add_melody"]
    add_melody: BoolParam,
}

impl PluginParams {
    fn accompany_setting(&self) -> accompany::Setting {
        accompany::Setting {
            mode: self.accompany.value(),
            loop_bars: self.loop_bars.value().max(1) as u32,
            model: self.model.value(),
            input: self.input_role.value(),
            add: [
                self.add_bass.value(),
                self.add_chords.value(),
                self.add_melody.value(),
            ],
        }
    }
}

impl Default for PluginParams {
    fn default() -> Self {
        Self {
            model: EnumParam::new("Model", ModelChoice::Transformer),
            part: EnumParam::new("Part", PartChoice::Drums),
            transport_sync: BoolParam::new("Transport Sync", true),
            tempo: FloatParam::new(
                "Tempo",
                120.0,
                FloatRange::Linear {
                    min: 40.0,
                    max: 240.0,
                },
            )
            .with_unit(" BPM")
            .with_value_to_string(formatters::v2s_f32_rounded(0)),
            temperature: FloatParam::new(
                "Temperature",
                0.9,
                FloatRange::Linear { min: 0.1, max: 1.5 },
            )
            .with_unit(" T")
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            top_k: IntParam::new(
                "Top K",
                40,
                IntRange::Linear {
                    min: 0,
                    max: VOCAB_SIZE as i32,
                },
            ),
            top_p: FloatParam::new("Top P", 0.92, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_value_to_string(formatters::v2s_f32_rounded(2)),
            repetition_penalty: FloatParam::new(
                "Repetition Penalty",
                1.08,
                FloatRange::Linear { min: 1.0, max: 1.5 },
            )
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            midi_trigger: BoolParam::new("MIDI Trigger", true),
            midi_thru: BoolParam::new("MIDI Thru", false),
            follow_input: BoolParam::new("Follow Input", false),
            follow_bars: IntParam::new("Follow Bars", 2, IntRange::Linear { min: 1, max: 4 }),
            input_channel: IntParam::new("Input Channel", 1, IntRange::Linear { min: 1, max: 16 }),
            output_channel: IntParam::new(
                "Output Channel",
                1,
                IntRange::Linear { min: 1, max: 16 },
            ),
            voice_stack: IntParam::new(
                "Voice Stack",
                2,
                IntRange::Linear {
                    min: 1,
                    max: MAX_VOICES as i32,
                },
            ),
            self_feedback: BoolParam::new("Self Feedback", true),
            keep_state: BoolParam::new("Keep State", true),
            model_velocity: BoolParam::new("Model Velocity", true),
            velocity: FloatParam::new("Velocity", 1.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_value_to_string(formatters::v2s_f32_rounded(2)),
            density: FloatParam::new(
                "Density",
                0.0,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            velocity_gate: IntParam::new("Velocity Gate", 1, IntRange::Linear { min: 0, max: 127 }),
            chunk_size: IntParam::new(
                "Chunk Size",
                CHUNK_TOKENS_DEFAULT as i32,
                IntRange::Linear { min: 16, max: 128 },
            ),
            lookahead: FloatParam::new(
                "Lookahead",
                0.35,
                FloatRange::Linear {
                    min: 0.05,
                    max: 1.0,
                },
            )
            .with_unit(" s")
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            seed: IntParam::new("Seed", 42, IntRange::Linear { min: 0, max: 9999 }),
            accompany: EnumParam::new("Accompany", AccompanyMode::Off),
            loop_bars: IntParam::new("Loop Bars", 4, IntRange::Linear { min: 1, max: 16 }),
            input_role: EnumParam::new("Input Is", InputRole::Melody),
            add_bass: BoolParam::new("Add Bass", true),
            add_chords: BoolParam::new("Add Chords", true),
            add_melody: BoolParam::new("Add Melody", true),
        }
    }
}

fn samples_per_tick(sample_rate: f32, bpm: f32) -> f64 {
    f64::from(sample_rate) * 60.0 / (f64::from(bpm.max(1.0)) * TICKS_PER_QUARTER)
}

fn lookahead_samples(sample_rate: f32, lookahead_s: f32) -> u64 {
    (f64::from(lookahead_s.clamp(0.05, 1.0)) * f64::from(sample_rate)).round() as u64
}

/// Stacked voices are laid out on consecutive MIDI channels from the base
/// `Output Channel`, wrapping at 16. Returns a 0-based channel number.
fn voice_channel_number(base: u8, voice: u8) -> u8 {
    (base + voice % MAX_VOICES as u8) % 16
}

// Density is applied while sampling (`sp_midi::density`): the model plays
// more often itself. The rule-based `sp_midi::infill` remains in the library
// for experiments.

// Sampling is shared with the CLI in `sp_midi::runtime`.

/// Decoder and prompt for one stacked voice. All voices share a single global
/// tick timeline, so their events can be merged into one ordered ring.
struct StreamState {
    decoder: RefCell<PlayDecoder>,
    prompt: Vec<usize>,
    tick_offset: Cell<u64>,
    /// Tokens this voice has generated since it last restarted, most recent
    /// last. Follow Input puts the end of it after the input prompt.
    generated: Vec<usize>,
    /// This voice's model state between chunks, when Keep State is on.
    carry: RefCell<Carry>,
}

impl StreamState {
    fn new(format: &PlayFormat) -> Self {
        Self {
            decoder: RefCell::new(format.decoder()),
            prompt: vec![BOS_ID],
            tick_offset: Cell::new(0),
            generated: Vec::new(),
            carry: RefCell::new(Carry::default()),
        }
    }

    /// Restart this voice from `<BOS>`, optionally seeding the first note pair.
    fn restart(&mut self, format: &PlayFormat, seed_note: Option<(u8, u8)>) -> Vec<usize> {
        self.decoder.replace(format.decoder());
        self.generated.clear();
        self.carry.get_mut().clear();
        self.tick_offset.set(0);
        match seed_note {
            Some((key, velocity)) => format.seed(key, velocity),
            None => vec![BOS_ID],
        }
    }

    fn global_tick(&self) -> u64 {
        self.tick_offset
            .get()
            .saturating_add(self.decoder.borrow().tick())
    }
}

/// Apply a host trigger at a chunk boundary without changing the stream ID.
/// Keeping the ID means notes already in the ring are still valid; setting the
/// offset to the previous end tick means the seeded chunk continues the same
/// timeline instead of overlapping it.
fn seed_streams(format: &PlayFormat, streams: &mut [StreamState], seed_note: Option<(u8, u8)>) {
    for (index, stream) in streams.iter_mut().enumerate() {
        let continue_from = stream.global_tick();
        stream.prompt = stream.restart(format, if index == 0 { seed_note } else { None });
        stream.tick_offset.set(continue_from);
    }
}

/// The band for a setting, or `None` when Accompany is off or can't load.
fn load_companion(setting: accompany::Setting) -> Option<Companion> {
    Companion::new(setting).unwrap_or_else(|error| {
        eprintln!("sp-midi: could not load the accompanist: {error:#}");
        None
    })
}

/// The bar the host's song is in, from 0. A session's tick 0 is its start.
fn song_bar(shared: &Shared) -> u64 {
    if shared.sync_active.load(Ordering::SeqCst) {
        (load_f64(&shared.bar_start_beats) / 4.0).round().max(0.0) as u64
    } else {
        0
    }
}

/// Restart every stacked voice together. This is used for seed changes, host
/// NoteOn triggers, transport restarts, and voice-stack size changes.
#[allow(clippy::too_many_arguments)]
fn restart_session(
    shared: &Shared,
    format: &PlayFormat,
    streams: &mut [StreamState],
    stream_id: &mut u32,
    next_voice: &mut i32,
    sample_rate: f32,
    lookahead_s: f32,
    seed_note: Option<(u8, u8)>,
) {
    *stream_id = stream_id.wrapping_add(1);
    *next_voice = next_voice.wrapping_add(MAX_VOICES as i32);
    shared.active_stream.store(*stream_id, Ordering::SeqCst);
    shared
        .voice_count
        .store(streams.len() as u8, Ordering::SeqCst);
    let playhead = shared.playhead.load(Ordering::SeqCst);
    shared.origin.store(
        (playhead + lookahead_samples(sample_rate, lookahead_s)) as i64,
        Ordering::SeqCst,
    );
    // Anchor the stream on an absolute sample, not on a per-block BBT value.
    // Hosts such as REAPER can render with the transport stopped and advance
    // only `pos_samples`; deriving the bar start once here keeps that render
    // aligned without needing BBT to change inside the process call.
    let anchor = if shared.sync_active.load(Ordering::SeqCst) {
        let pos_samples = shared.pos_samples.load(Ordering::SeqCst);
        let bpm = load_f64(&shared.tempo).max(1.0);
        let samples_per_beat = f64::from(sample_rate) * 60.0 / bpm;
        let into_bar_beats =
            (load_f64(&shared.pos_beats) - load_f64(&shared.bar_start_beats)).max(0.0);
        pos_samples - (into_bar_beats * samples_per_beat).round() as i64
    } else {
        playhead as i64 + lookahead_samples(sample_rate, lookahead_s) as i64
    };
    shared.anchor_samples.store(anchor.max(0), Ordering::SeqCst);
    shared.generated_through.store(-1, Ordering::SeqCst);
    shared.target_tick.store(0, Ordering::SeqCst);
    shared.generation.fetch_add(1, Ordering::SeqCst);

    for (index, stream) in streams.iter_mut().enumerate() {
        // Only the first voice is seeded by a host note; the others stay
        // independent so the stack sounds like layers, not copies.
        let seed = if index == 0 { seed_note } else { None };
        stream.prompt = stream.restart(format, seed);
    }
}

/// End a note when its key is struck again in the same voice. Notes can be longer
/// than the gap to the next one, and the old note's later off would otherwise
/// cut the new note short. `events` holds each voice's notes in the order they
/// were made, and every off that is still to come: a voice only adds notes after
/// the tick up to which events have been queued.
fn release_struck_keys(events: &mut [PendingEvent]) {
    // Index of the latest off for each voice and key.
    let mut offs = [[None::<usize>; 128]; MAX_VOICES];
    for index in 0..events.len() {
        let voice = usize::from(events[index].voice).min(MAX_VOICES - 1);
        match events[index].kind {
            RingEventKind::NoteOn { key, .. } => {
                let tick = events[index].tick;
                if let Some(off) = offs[voice][usize::from(key & 127)].take() {
                    events[off].tick = events[off].tick.min(tick);
                }
            }
            RingEventKind::NoteOff { key, .. } => {
                offs[voice][usize::from(key & 127)] = Some(index);
            }
            RingEventKind::Restart => {}
        }
    }
}

fn cancel_voices(
    context: &mut impl ProcessContext<SpMidiVst3>,
    timing: u32,
    voices: &mut [[Option<i32>; 128]; MAX_VOICES],
    base_channel: u8,
) {
    for (voice_index, voice_notes) in voices.iter_mut().enumerate() {
        let channel = Channel::Number(voice_channel_number(base_channel, voice_index as u8));
        for (key, voice) in voice_notes.iter_mut().enumerate() {
            if let Some(id) = *voice {
                let _ = context.try_send_event(NoteEvent::NoteOff {
                    timing,
                    voice_id: VoiceID::ID(id),
                    channel,
                    key: Key::Number(key as u8),
                    velocity: 0.0,
                });
                *voice = None;
            }
        }
    }
}

fn generation_worker(
    shared: Arc<Shared>,
    params: Arc<PluginParams>,
    sample_rate: f32,
    editor_state: Arc<EguiEditorState>,
    repaint: RepaintNotifier,
) {
    let mut choice = Choice::of(&params);
    let (mut model, mut format) = match choice.load_with_format() {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("sp-midi: could not load embedded checkpoint: {error:#}");
            return;
        }
    };
    eprintln!(
        "sp-midi: generator ready ({}, {} tokens context, {} layers)",
        model.label(),
        model.config().num_tokens,
        model.config().num_layers
    );

    let mut seed = params.seed.value() as u64;
    let mut rng = StdRng::seed_from_u64(seed);
    let voice_count = params.voice_stack.value().clamp(1, MAX_VOICES as i32) as usize;
    let mut streams: Vec<StreamState> = (0..voice_count)
        .map(|_| StreamState::new(&format))
        .collect();
    let mut stream_id = 0u32;
    let mut next_voice = 0i32;
    let mut last_control = shared.control.load(Ordering::SeqCst);
    let mut last_transport_revision = shared.transport_revision.load(Ordering::SeqCst);
    let mut input = InputHistory::new();
    // Events past the slowest voice, kept until every voice has reached them.
    // The audio thread reads the ring in order and stops at the first event
    // not yet due, so an event pushed ahead of an earlier one delays it.
    let mut held: Vec<PendingEvent> = Vec::new();
    let mut accompany = params.accompany_setting();
    let mut companion = load_companion(accompany);

    restart_session(
        &shared,
        &format,
        &mut streams,
        &mut stream_id,
        &mut next_voice,
        sample_rate,
        params.lookahead.value(),
        None,
    );
    if let Some(companion) = &mut companion {
        companion.restart(song_bar(&shared));
    }

    while !shared.stop.load(Ordering::SeqCst) {
        let new_seed = params.seed.value() as u64;
        let seed_changed = new_seed != seed;
        if seed_changed {
            seed = new_seed;
            rng = StdRng::seed_from_u64(seed);
        }

        let requested_voices = params.voice_stack.value().clamp(1, MAX_VOICES as i32) as usize;
        let voices_changed = requested_voices != streams.len();
        if voices_changed {
            streams = (0..requested_voices)
                .map(|_| StreamState::new(&format))
                .collect();
        }

        // Switching models restarts the streams: the new model's state has
        // nothing to do with the old prompt. If loading fails the old model
        // keeps playing.
        let requested_model = Choice::of(&params);
        let model_changed = requested_model != choice;
        if model_changed {
            choice = requested_model;
            match choice.load_with_format() {
                Ok(loaded) => {
                    eprintln!("sp-midi: switched to {}", choice.label());
                    (model, format) = loaded;
                }
                Err(error) => eprintln!("sp-midi: could not load {}: {error:#}", choice.label()),
            }
        }

        let accompany_changed = params.accompany_setting() != accompany;
        if accompany_changed {
            accompany = params.accompany_setting();
            companion = load_companion(accompany);
        }

        let control = shared.control.load(Ordering::SeqCst);
        let control_changed = control != last_control;
        if control_changed {
            last_control = control;
        }
        let revision = shared.transport_revision.load(Ordering::SeqCst);
        let revision_changed = revision != last_transport_revision;
        if revision_changed {
            last_transport_revision = revision;
        }

        // Follow Input replaces the one-note seed once there is input to follow.
        let follow = params.follow_input.value();
        let following = follow && !input.is_empty();
        let seed_note = if revision_changed || following || !params.midi_trigger.value() {
            None
        } else {
            let pitch = shared.trigger_pitch.load(Ordering::SeqCst);
            let velocity = shared.trigger_velocity.load(Ordering::SeqCst);
            (pitch != NO_TRIGGER).then_some((pitch, velocity))
        };
        if seed_changed || voices_changed || revision_changed || model_changed || accompany_changed
        {
            restart_session(
                &shared,
                &format,
                &mut streams,
                &mut stream_id,
                &mut next_voice,
                sample_rate,
                params.lookahead.value(),
                seed_note,
            );
            // The new session has a new tick timeline.
            input.clear();
            held.clear();
            if let Some(companion) = &mut companion {
                companion.restart(song_bar(&shared));
            }
        } else if control_changed && !following {
            // A host NoteOn seeds the next chunk but must not throw away notes
            // already queued for the current one.
            seed_streams(&format, &mut streams, seed_note);
        }

        // A stopped DAW transport pauses generation. Standalone and hosts
        // without BBT info stay free-running, so the plugin remains usable.
        if params.transport_sync.value()
            && shared.sync_active.load(Ordering::SeqCst)
            && !shared.playing.load(Ordering::SeqCst)
        {
            thread::sleep(Duration::from_millis(10));
            continue;
        }

        // Pull-based generation: the audio thread publishes the tick it needs
        // for the current block (plus lookahead). The worker fills that target
        // and then sleeps, instead of sleeping once per event against a wall
        // clock. This is what lets an offline render drain the ring while the
        // worker catches up without either side deadlocking.
        let target_tick = shared.target_tick.load(Ordering::SeqCst);
        if target_tick < 0 || shared.generated_through.load(Ordering::SeqCst) >= target_tick {
            thread::sleep(Duration::from_millis(1));
            continue;
        }

        // Notes played in since the last chunk. Notes stamped in an earlier
        // session are on another timeline and are dropped.
        let session = shared.generation.load(Ordering::SeqCst);
        while let Some(event) = shared.input.pop() {
            if event.generation != session {
                continue;
            }
            if let Some(companion) = &mut companion {
                companion.note(event.tick, event.key, event.velocity);
                continue;
            }
            if !follow {
                continue;
            }
            if event.velocity > 0 {
                input.note_on(event.tick, event.key, event.velocity);
            } else {
                input.note_off(event.tick, event.key);
            }
        }
        let heard = shared.heard_tick.load(Ordering::Acquire);
        let mut from_input = false;
        if companion.is_none()
            && follow
            && heard >= 0
            && shared.heard_generation.load(Ordering::Acquire) == session
        {
            let heard = heard as u64;
            let bars = params.follow_bars.value().clamp(1, 4) as u32;
            input.forget_before(heard.saturating_sub(8 * BAR));
            let context = model.config().num_tokens;
            for stream in streams.iter_mut() {
                // The input's last bars, moved on by whole bars to end where
                // this voice carries on, then the voice's own recent tokens.
                // Without input in the window the voice keeps its usual prompt.
                let notes = input.window(stream.global_tick(), heard, bars);
                let length = BAR * u64::from(bars);
                if let Some(prompt) = input_prompt(format.codec(), &notes, length, context) {
                    let mut tokens = prompt.tokens;
                    tokens.extend_from_slice(format.anchored_tail(&stream.generated, context));
                    stream.prompt = tokens;
                    from_input = true;
                }
            }
        }

        if companion.is_none() && shared.following.swap(from_input, Ordering::Relaxed) != from_input
        {
            eprintln!(
                "sp-midi: {}",
                if from_input {
                    "following the input"
                } else {
                    "no input to follow"
                }
            );
        }

        let sampling = SamplingOptions {
            temperature: params.temperature.value().clamp(0.1, 1.5),
            top_k: params.top_k.value().max(0) as usize,
            top_p: params.top_p.value().clamp(0.0, 1.0),
            repetition_penalty: params.repetition_penalty.value().clamp(1.0, 1.5),
        };
        // Density makes the model itself play more or less often. Above 0, note
        // and rest lengths are capped (half bar at 0.25 down to a 16th at 1);
        // below 0 they have a floor (16th at -0.25 up to a half bar at -1). The
        // model still picks every pitch and drum. See sp_midi::density.
        let shaping =
            DensityShaping::new(params.density.value(), DensityMode::Cap).opening_with_note();
        let chunk_size = params.chunk_size.value().clamp(16, 128) as usize;
        let velocity = params.velocity.value().clamp(0.0, 1.0);
        let model_velocity = params.model_velocity.value();
        let self_feedback = params.self_feedback.value();
        let keep_state = params.keep_state.value();
        let base_generation = shared.generation.load(Ordering::SeqCst);
        let mut pending: Vec<PendingEvent> = Vec::new();
        let mut next_prompts: Vec<Vec<usize>> = Vec::with_capacity(streams.len());
        let mut next_generated: Vec<Vec<usize>> = Vec::with_capacity(streams.len());
        let aborted = Cell::new(false);

        if let Some(companion) = &mut companion {
            let listening = !companion.is_playing();
            let heard_now = if shared.heard_generation.load(Ordering::Acquire) == session {
                heard.max(0) as u64
            } else {
                0
            };
            let bpm = if shared.sync_active.load(Ordering::SeqCst) {
                load_f64(&shared.tempo) as f32
            } else {
                params.tempo.value()
            };
            let lookahead = lookahead_samples(sample_rate, params.lookahead.value()) as f64
                / samples_per_tick(sample_rate, bpm);
            let style = Style {
                sampling,
                density: params.density.value(),
            };
            match companion.next(heard_now, lookahead.ceil() as u64, style, &mut rng) {
                Ok(notes) => {
                    for timed in notes {
                        let voice = timed.note.role as u8;
                        let note = timed.note.note;
                        let id = next_voice;
                        next_voice = next_voice.wrapping_add(1);
                        let chosen = f32::from(note.velocity) / 127.0;
                        let velocity =
                            sp_midi::runtime::note_velocity(chosen, velocity, model_velocity);
                        let mut push = |tick, kind| {
                            pending.push(PendingEvent {
                                stream_id,
                                tick,
                                voice,
                                kind,
                            })
                        };
                        push(
                            timed.tick,
                            RingEventKind::NoteOn {
                                key: note.pitch,
                                velocity,
                                voice: id,
                            },
                        );
                        push(
                            timed.tick + u64::from(note.duration),
                            RingEventKind::NoteOff {
                                key: note.pitch,
                                voice: id,
                            },
                        );
                    }
                }
                Err(error) => eprintln!("sp-midi: accompanying failed: {error:#}"),
            }
            if listening && companion.is_playing() {
                eprintln!("sp-midi: accompanying");
            }
            shared
                .following
                .store(companion.is_playing(), Ordering::Relaxed);
        }

        // Each stacked voice gets its own model call and decoder. Their events
        // are converted to the shared tick timeline before being merged.
        // With an accompanist they rest.
        let voices = if companion.is_some() {
            0
        } else {
            streams.len()
        };
        for (voice_index, stream) in streams.iter().take(voices).enumerate() {
            // A voice already past the target waits for the others. Without
            // this a voice that rests a lot runs bars ahead of the rest.
            if stream.global_tick() as i64 > target_tick {
                next_generated.push(stream.generated.clone());
                next_prompts.push(stream.prompt.clone());
                continue;
            }
            let skip = Cell::new(stream.prompt.len());
            let start_offset = stream.tick_offset.get();
            let raw: RefCell<Vec<MusicEvent>> = RefCell::new(Vec::new());
            let saw_eos = Cell::new(false);
            let mut tokens = format.sampler(&stream.prompt, sampling, shaping);

            // `infer_with_sampler` replays the prompt through its callback;
            // those tokens belong to the previous chunk and must not be
            // decoded twice. The sampler sees the raw logits only for new
            // tokens, so its repetition state starts from the prompt.
            let callback = |token| {
                if aborted.get()
                    || shared.stop.load(Ordering::SeqCst)
                    || shared.generation.load(Ordering::SeqCst) != base_generation
                {
                    aborted.set(true);
                    return;
                }
                if skip.get() > 0 {
                    skip.set(skip.get() - 1);
                    return;
                }
                let mut events = Vec::new();
                stream.decoder.borrow_mut().push(token, &mut events);
                for event in events {
                    if matches!(event.kind, MusicEventKind::Restart) {
                        saw_eos.set(true);
                    }
                    raw.borrow_mut().push(event);
                }
            };
            let sampler = |rng: &mut StdRng, logits: &[f32]| {
                if aborted.get()
                    || shared.stop.load(Ordering::SeqCst)
                    || shared.generation.load(Ordering::SeqCst) != base_generation
                {
                    aborted.set(true);
                    return EOS_ID;
                }
                tokens.next(rng, logits)
            };
            let result = if keep_state {
                stream.carry.borrow_mut().infer_with_sampler(
                    &mut model,
                    &mut rng,
                    &stream.prompt,
                    chunk_size,
                    callback,
                    sampler,
                )
            } else {
                model.infer_with_sampler(&mut rng, &stream.prompt, chunk_size, callback, sampler)
            };
            let generated = match result {
                Ok(tokens) => tokens,
                Err(error) => {
                    eprintln!("sp-midi: generation failed: {error}");
                    aborted.set(true);
                    break;
                }
            };
            if aborted.get() {
                break;
            }

            // Convert decoder-local ticks to the shared timeline. An `<EOS>`
            // restart keeps the voice at the same point on that timeline.
            let mut offset = start_offset;
            let mut converted = Vec::with_capacity(raw.borrow().len());
            for event in raw.into_inner() {
                let tick = offset.saturating_add(event.tick);
                if matches!(event.kind, MusicEventKind::Restart) {
                    offset = tick;
                    continue;
                }
                converted.push(MusicEvent {
                    tick,
                    kind: event.kind,
                });
            }
            stream.tick_offset.set(offset);

            let dense = converted;

            // Decoded notes keep note/off pairs adjacent, so a single rolling
            // voice ID is enough for this voice's note-offs.
            let mut active_id: Option<i32> = None;
            for event in dense {
                let kind = match event.kind {
                    MusicEventKind::NoteOn {
                        pitch,
                        velocity: chosen,
                    } => {
                        let id = next_voice;
                        next_voice = next_voice.wrapping_add(1);
                        active_id = Some(id);
                        RingEventKind::NoteOn {
                            key: pitch,
                            velocity: sp_midi::runtime::note_velocity(
                                chosen,
                                velocity,
                                model_velocity,
                            ),
                            voice: id,
                        }
                    }
                    MusicEventKind::NoteOff { pitch } => {
                        let id = active_id
                            .take()
                            .unwrap_or_else(|| next_voice.wrapping_sub(1));
                        RingEventKind::NoteOff {
                            key: pitch,
                            voice: id,
                        }
                    }
                    MusicEventKind::Restart => RingEventKind::Restart,
                };
                pending.push(PendingEvent {
                    stream_id,
                    tick: event.tick,
                    voice: voice_index as u8,
                    kind,
                });
            }

            next_generated.push(if saw_eos.get() {
                Vec::new()
            } else {
                let mut tokens = stream.generated.clone();
                tokens.extend_from_slice(&generated[stream.prompt.len().min(generated.len())..]);
                let keep = tokens.len().saturating_sub(2 * model.config().num_tokens);
                tokens.drain(..keep);
                tokens
            });
            next_prompts.push(if saw_eos.get() || !self_feedback {
                vec![BOS_ID]
            } else {
                let from = generated.len().saturating_sub(model.config().num_tokens);
                generated[from..].to_vec()
            });
        }

        if aborted.get() {
            continue;
        }
        for ((stream, prompt), generated) in
            streams.iter_mut().zip(next_prompts).zip(next_generated)
        {
            stream.prompt = prompt;
            stream.generated = generated;
        }

        // Global tick order is what makes the stacked voices line up as a
        // chord/groove instead of arriving in generation order. Only events up
        // to the slowest voice can be queued: a later chunk of that voice may
        // still add earlier ones.
        held.extend(pending);
        release_struck_keys(&mut held);
        held.sort_by_key(|event| (event.tick, event.voice));
        let through = match &companion {
            // Notes for this tick on are still to be made up.
            Some(companion) => companion.tick().saturating_sub(1),
            None => streams
                .iter()
                .map(|stream| stream.global_tick())
                .min()
                .unwrap_or(0),
        };
        let ready = held.partition_point(|event| event.tick <= through);
        let mut enqueued = true;
        for event in held.drain(..ready) {
            if shared.stop.load(Ordering::SeqCst)
                || shared.generation.load(Ordering::SeqCst) != base_generation
            {
                enqueued = false;
                break;
            }

            if matches!(event.kind, RingEventKind::NoteOn { .. }) {
                shared.notes_out.fetch_add(1, Ordering::Relaxed);
            }
            let ring_event = RingEvent {
                stream_id: event.stream_id,
                tick: event.tick,
                voice: event.voice,
                kind: event.kind,
            };
            while !shared.ring.push(ring_event) {
                if shared.stop.load(Ordering::SeqCst)
                    || shared.generation.load(Ordering::SeqCst) != base_generation
                    || (shared.sync_active.load(Ordering::SeqCst)
                        && !shared.playing.load(Ordering::SeqCst))
                {
                    enqueued = false;
                    break;
                }
                // The audio thread drains the ring while an offline render
                // waits for this progress, so this is only a short backpressure
                // yield, not a deadlock.
                thread::sleep(Duration::from_millis(1));
            }
            if !enqueued {
                break;
            }
        }

        // Only publish progress after every event in the chunk is in the ring.
        // Use the slowest stacked voice: the render block is not complete until
        // all voices have reached it.
        if enqueued
            && !shared.stop.load(Ordering::SeqCst)
            && shared.generation.load(Ordering::SeqCst) == base_generation
        {
            shared
                .generated_through
                .fetch_max(through as i64, Ordering::SeqCst);
        }

        if editor_state.is_open() {
            repaint.request_repaint();
        }
    }
}

fn cancel_thru_voices(
    context: &mut impl ProcessContext<SpMidiVst3>,
    channel: Channel,
    thru_active: &mut [bool; 128],
) {
    for (key, active) in thru_active.iter_mut().enumerate() {
        if *active {
            let _ = context.try_send_event(NoteEvent::NoteOff {
                timing: 0,
                voice_id: VoiceID::ID(-1 - key as i32),
                channel,
                key: Key::Number(key as u8),
                velocity: 0.0,
            });
            *active = false;
        }
    }
}

/// Detect a transport start, a fresh sync activation, or a loop/locate jump.
fn transport_restarted(
    was_sync: bool,
    was_playing: bool,
    playing: bool,
    last_beats: Option<f64>,
    beats: Option<f64>,
) -> bool {
    if !was_sync {
        return true;
    }
    if playing && !was_playing {
        return true;
    }
    matches!((last_beats, beats), (Some(prev), Some(now)) if (now - prev).abs() > 0.5)
}

// -----------------------------------------------------------------------------
// Editor
// -----------------------------------------------------------------------------

struct OpenEditorState {
    _egui_ctx: egui::Context,
    nice_gui_ctx: GuiContext,
}

pub struct SpMidiEditor {
    open_state: Option<OpenEditorState>,
    params: Arc<PluginParams>,
    shared: Arc<Shared>,
}

fn toggle_card(
    ui: &mut egui::Ui,
    setter: &ParamSetter<'_>,
    param: &BoolParam,
    title: &str,
    description: &str,
    accent: Color32,
) {
    let value = param.value();
    let size = Vec2::new(ui.available_width(), 44.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fill = if value { PANEL_HOVER } else { PANEL };
    ui.painter().rect_filled(rect, 8.0, fill);
    if value {
        let stripe = egui::Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height()));
        ui.painter().rect_filled(stripe, 1.5, accent);
    }

    let text_x = rect.min.x + 12.0;
    ui.painter().text(
        egui::pos2(text_x, rect.min.y + 15.0),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(13.0),
        if value { TEXT } else { MUTED },
    );
    ui.painter().text(
        egui::pos2(text_x, rect.min.y + 31.0),
        Align2::LEFT_CENTER,
        description,
        FontId::proportional(10.0),
        MUTED,
    );

    let pill = egui::Rect::from_center_size(
        egui::pos2(rect.max.x - 28.0, rect.center().y),
        Vec2::new(34.0, 17.0),
    );
    ui.painter()
        .rect_filled(pill, 8.5, if value { accent } else { ACCENT_DIM });
    ui.painter().text(
        pill.center(),
        Align2::CENTER_CENTER,
        if value { "ON" } else { "OFF" },
        FontId::proportional(10.0),
        if value { BG } else { TEXT },
    );

    if response.clicked() {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, !value);
        setter.end_set_parameter(param);
    }
}

fn param_row<P: Param>(
    ui: &mut egui::Ui,
    setter: &ParamSetter<'_>,
    param: &P,
    label: &str,
    hint: &str,
) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.set_min_height(20.0);
        ui.label(RichText::new(label).size(12.0).color(TEXT));
        ui.add(widgets::ParamSlider::for_param(param, setter).with_width(118.0));
    });
    ui.label(RichText::new(hint).size(10.0).color(MUTED));
}

/// A drop-down for an enum parameter. Host automation still sees an ordinary
/// parameter.
fn choice_menu<T: Enum + PartialEq + Copy + 'static>(
    ui: &mut egui::Ui,
    setter: &ParamSetter<'_>,
    param: &EnumParam<T>,
    (name, hint): (&str, &str),
    (choices, label): (&[T], fn(T) -> &'static str),
) {
    let current = param.value();
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.set_min_height(20.0);
        ui.label(RichText::new(name).size(12.0).color(TEXT));
        egui::ComboBox::from_id_salt(("sp-midi", name))
            .selected_text(label(current))
            .width(118.0)
            .show_ui(ui, |ui| {
                let mut selected = current;
                for &choice in choices {
                    ui.selectable_value(&mut selected, choice, label(choice));
                }
                if selected != current {
                    setter.begin_set_parameter(param);
                    setter.set_parameter(param, selected);
                    setter.end_set_parameter(param);
                }
            });
    });
    ui.label(RichText::new(hint).size(10.0).color(MUTED));
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).size(10.0).strong().color(ACCENT));
    ui.add_space(4.0);
}

/// Pinned above the controls so the counters are visible without scrolling.
fn status_strip(ui: &mut egui::Ui, shared: &Shared) {
    let stream = shared.active_stream.load(Ordering::Relaxed);
    let voices = shared.voice_count.load(Ordering::Relaxed);
    let notes = shared.notes_out.load(Ordering::Relaxed);
    let host_notes = shared.host_notes.load(Ordering::Relaxed);
    let send_errors = shared.send_errors.load(Ordering::Relaxed);
    let triggers = shared.triggers.load(Ordering::Relaxed);
    let pitch = shared.trigger_pitch.load(Ordering::Relaxed);
    let last = if pitch == NO_TRIGGER {
        "-".to_string()
    } else {
        format!("N{pitch}")
    };
    let sync_active = shared.sync_active.load(Ordering::Relaxed);
    let clock = if sync_active {
        let state = if shared.offline.load(Ordering::Relaxed) {
            "render"
        } else if shared.playing.load(Ordering::Relaxed) {
            "play"
        } else {
            "stop"
        };
        format!("host {:.0} BPM · {state}", load_f64(&shared.tempo))
    } else {
        "free running".to_string()
    };

    egui::Frame::new()
        .fill(PANEL)
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, ACCENT);
                ui.label(
                    RichText::new("sp-midi engine")
                        .size(11.0)
                        .strong()
                        .color(TEXT),
                );
                ui.label(RichText::new(clock).size(11.0).color(ACCENT));
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "{notes} queued / {host_notes} sent / {send_errors} refused · {triggers} triggers · last {last}"
                ))
                .size(11.0)
                .color(TEXT),
            );
            ui.label(
                RichText::new(format!(
                    "{voices} voices · stream {stream}{}",
                    if shared.following.load(Ordering::Relaxed) {
                        " · with the input"
                    } else {
                        ""
                    }
                ))
                    .size(10.0)
                    .color(MUTED),
            );
        });
}

impl NiceEguiApp for SpMidiEditor {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut nice_plug_egui::Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = BG;
        visuals.panel_fill = BG;
        visuals.extreme_bg_color = BG;
        visuals.widgets.inactive.bg_fill = PANEL;
        visuals.widgets.hovered.bg_fill = PANEL_HOVER;
        visuals.widgets.active.bg_fill = ACCENT;
        visuals.widgets.inactive.fg_stroke.color = TEXT;
        visuals.widgets.hovered.fg_stroke.color = TEXT;
        visuals.widgets.active.fg_stroke.color = BG;
        visuals.selection.bg_fill = ACCENT;
        egui_ctx.set_visuals(visuals);
        self.open_state = Some(OpenEditorState {
            _egui_ctx: egui_ctx,
            nice_gui_ctx,
        });
        Ok(())
    }

    fn editor_closed(&mut self) {
        self.open_state = None;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut nice_plug_egui::Frame) {
        let Some(state) = self.open_state.as_mut() else {
            return;
        };
        let setter = state.nice_gui_ctx.param_setter();

        egui::Frame::new()
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (bar, _) = ui.allocate_exact_size(Vec2::new(5.0, 34.0), Sense::hover());
                    ui.painter().rect_filled(bar, 2.5, ACCENT);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("SP / MIDI").size(20.0).strong().color(TEXT));
                        ui.label(
                            RichText::new("embedded model · live generator")
                                .size(10.0)
                                .color(MUTED),
                        );
                    });
                });
                ui.add_space(8.0);
                status_strip(ui, &self.shared);
                ui.add_space(10.0);

                let tempo_hint = if self.params.transport_sync.value() {
                    "host tempo when available; 96 ticks per quarter"
                } else {
                    "free-running tempo; 96 ticks per quarter"
                };

                ui.columns(4, |columns| {
                    let [clock, model, play, band] = columns else {
                        return;
                    };

                    section_label(clock, "CLOCK");
                    toggle_card(
                        clock,
                        &setter,
                        &self.params.transport_sync,
                        "Transport Sync",
                        "follow DAW tempo, BBT position and play state",
                        MAGENTA,
                    );
                    param_row(clock, &setter, &self.params.tempo, "Tempo", tempo_hint);
                    clock.add_space(12.0);
                    section_label(clock, "ROUTING");
                    toggle_card(
                        clock,
                        &setter,
                        &self.params.midi_trigger,
                        "MIDI Trigger",
                        "host NoteOn seeds the next prompt",
                        ACCENT,
                    );
                    clock.add_space(5.0);
                    toggle_card(
                        clock,
                        &setter,
                        &self.params.midi_thru,
                        "MIDI Thru",
                        "monitor incoming notes to the output",
                        MAGENTA,
                    );
                    clock.add_space(5.0);
                    toggle_card(
                        clock,
                        &setter,
                        &self.params.follow_input,
                        "Follow Input",
                        "carry on in the style of the notes played in",
                        ACCENT,
                    );
                    param_row(
                        clock,
                        &setter,
                        &self.params.follow_bars,
                        "Follow Bars",
                        "how many of the last bars played make the prompt",
                    );
                    param_row(
                        clock,
                        &setter,
                        &self.params.velocity_gate,
                        "Velocity Gate",
                        "ignore host notes below this velocity",
                    );
                    param_row(
                        clock,
                        &setter,
                        &self.params.input_channel,
                        "Input Channel",
                        "trigger/thru listen on MIDI channel 1-16",
                    );
                    param_row(
                        clock,
                        &setter,
                        &self.params.output_channel,
                        "Output Channel",
                        "generated and thru notes use MIDI channel 1-16",
                    );

                    section_label(model, "MODEL");
                    choice_menu(
                        model,
                        &setter,
                        &self.params.part,
                        (
                            "Part",
                            match self.params.part.value() {
                                PartChoice::Drums => "GM drum notes, for a drum kit",
                                PartChoice::Melodic => {
                                    "one instrument's line or chords; try Voice Stack 1"
                                }
                                PartChoice::Piano => {
                                    "free-time classical piano; use Voice Stack 1, Repetition Penalty 1.0"
                                }
                            },
                        ),
                        (&PartChoice::ALL, PartChoice::label),
                    );
                    choice_menu(
                        model,
                        &setter,
                        &self.params.model,
                        ("Model", "changing the part or model restarts the voices"),
                        (&ModelChoice::ALL, ModelChoice::label),
                    );
                    param_row(
                        model,
                        &setter,
                        &self.params.temperature,
                        "Temperature",
                        "softmax temperature; higher = more varied",
                    );
                    param_row(
                        model,
                        &setter,
                        &self.params.top_k,
                        "Top K",
                        "0 = off; keep the N most likely tokens",
                    );
                    param_row(
                        model,
                        &setter,
                        &self.params.top_p,
                        "Top P",
                        "1 = off; nucleus probability mass",
                    );
                    param_row(
                        model,
                        &setter,
                        &self.params.repetition_penalty,
                        "Repetition Penalty",
                        "1 = off; discourage recently used tokens",
                    );
                    param_row(
                        model,
                        &setter,
                        &self.params.seed,
                        "Seed",
                        "regenerates the RNG when changed",
                    );

                    section_label(play, "PERFORMANCE");
                    param_row(
                        play,
                        &setter,
                        &self.params.density,
                        "Density",
                        "0 = the model's own density; above 0 plays more often, below 0 less often",
                    );
                    param_row(
                        play,
                        &setter,
                        &self.params.voice_stack,
                        "Voice Stack",
                        "1-4 lines on consecutive channels from Output Channel",
                    );
                    play.add_space(6.0);
                    toggle_card(
                        play,
                        &setter,
                        &self.params.self_feedback,
                        "Self Feedback",
                        "generated tokens seed the next chunk",
                        ACCENT,
                    );
                    play.add_space(5.0);
                    toggle_card(
                        play,
                        &setter,
                        &self.params.keep_state,
                        "Keep State",
                        "carry the model's state between chunks instead of replaying",
                        MAGENTA,
                    );
                    play.add_space(5.0);
                    toggle_card(
                        play,
                        &setter,
                        &self.params.model_velocity,
                        "Model Velocity",
                        "play the model's velocities, scaled by Velocity",
                        MAGENTA,
                    );
                    param_row(
                        play,
                        &setter,
                        &self.params.velocity,
                        "Velocity",
                        "scales the model's velocities; with Model Velocity off, every note's velocity",
                    );
                    param_row(
                        play,
                        &setter,
                        &self.params.chunk_size,
                        "Chunk Size",
                        "tokens generated per inference call",
                    );
                    param_row(
                        play,
                        &setter,
                        &self.params.lookahead,
                        "Lookahead",
                        "scheduling buffer ahead of playback",
                    );

                    section_label(band, "ACCOMPANY");
                    choice_menu(
                        band,
                        &setter,
                        &self.params.accompany,
                        (
                            "Accompany",
                            match self.params.accompany.value() {
                                AccompanyMode::Off => "play other parts to go with the input",
                                AccompanyMode::Live => "plays along, guessing where you're going",
                                AccompanyMode::Loop => "listens to the loop once, then plays to it",
                            },
                        ),
                        (&AccompanyMode::ALL, AccompanyMode::label),
                    );
                    param_row(
                        band,
                        &setter,
                        &self.params.loop_bars,
                        "Loop Bars",
                        "length of the loop you play, for Loop",
                    );
                    choice_menu(
                        band,
                        &setter,
                        &self.params.input_role,
                        ("Input Is", "the part you play, on Input Channel"),
                        (&InputRole::ALL, InputRole::label),
                    );
                    band.add_space(6.0);
                    toggle_card(
                        band,
                        &setter,
                        &self.params.add_bass,
                        "Add Bass",
                        "on Output Channel",
                        ACCENT,
                    );
                    band.add_space(5.0);
                    toggle_card(
                        band,
                        &setter,
                        &self.params.add_chords,
                        "Add Chords",
                        "one channel up from Output Channel",
                        ACCENT,
                    );
                    band.add_space(5.0);
                    toggle_card(
                        band,
                        &setter,
                        &self.params.add_melody,
                        "Add Melody",
                        "two channels up; the part you play is never added",
                        ACCENT,
                    );
                });
            });
    }
}

pub struct SpMidiVst3 {
    params: Arc<PluginParams>,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    sample_rate: f32,
    playhead: u64,
    active_stream: u32,
    /// Ring events for each stacked voice and MIDI key currently sounding.
    active_voices: [[Option<i32>; 128]; MAX_VOICES],
    active_voice_count: u8,
    thru_active: [bool; 128],
    last_input_channel: u8,
    /// 0-based base channel; stacked voices occupy the following channels.
    last_output_channel: u8,
    transport_was_playing: bool,
    transport_was_sync: bool,
    transport_last_beats: Option<f64>,
    /// Previous host sample position, used to infer a render for this block
    /// only. Never latched, so normal playback cannot inherit render behaviour.
    last_pos_samples: Option<i64>,
    /// Wall-clock time of the previous process call. Render detection also uses
    /// how much faster calls arrive than the audio they represent, because
    /// REAPER does not always advance BBT or `pos_samples` while rendering.
    last_process_time: Option<Instant>,
    /// Local sample clock used only while rendering. Host BBT/sample positions
    /// can stay frozen during a render, so using this clock spaces MIDI events
    /// across the rendered audio instead of piling them onto frame 0.
    render_playhead: u64,
    /// Where the render's local sample clock meets the generator's ongoing tick
    /// timeline: `(render sample, stream tick)`. Keeping both halves lets the
    /// worker keep generating from its current tick while events are stamped on
    /// the render clock.
    render_origin: Option<(u64, u64)>,
    /// The generator session `render_origin` belongs to. A restart moves the
    /// stream's anchor, so the origin has to be worked out again.
    render_generation: u64,
    /// The host has set its offline processing mode.
    host_offline: bool,
    /// Samples the stream is ahead of the host's position, from loops the
    /// accompanist played straight through. A new stream starts it at 0.
    loop_shift: i64,
    last_block_beats: f64,
    /// Notes played in during this block, `(timing, key, velocity)`, held
    /// until the block's tick timeline is known. Velocity 0 is a note-off.
    input_block: [(u32, u8, u8); INPUT_PER_BLOCK],
    input_block_len: usize,
    editor_state: Arc<EguiEditorState>,
    repaint_notifier: RepaintNotifier,
    initial_editor: Option<SpMidiEditor>,
}

impl Default for SpMidiVst3 {
    fn default() -> Self {
        let params = Arc::new(PluginParams::default());
        let shared = Arc::new(Shared::new());
        Self {
            initial_editor: Some(SpMidiEditor {
                open_state: None,
                params: params.clone(),
                shared: shared.clone(),
            }),
            params,
            shared,
            worker: None,
            sample_rate: 48_000.0,
            playhead: 0,
            active_stream: 0,
            active_voices: [[None; 128]; MAX_VOICES],
            active_voice_count: 1,
            thru_active: [false; 128],
            last_input_channel: 0,
            last_output_channel: 0,
            transport_was_playing: false,
            transport_was_sync: false,
            transport_last_beats: None,
            last_pos_samples: None,
            last_process_time: None,
            render_playhead: 0,
            render_origin: None,
            render_generation: 0,
            host_offline: false,
            loop_shift: 0,
            last_block_beats: 0.0,
            input_block: [(0, 0, 0); INPUT_PER_BLOCK],
            input_block_len: 0,
            editor_state: EguiEditorState::from_size(MIN_WINDOW_SIZE, INITIAL_ZOOM_FACTOR),
            repaint_notifier: RepaintNotifier::new(),
        }
    }
}

impl SpMidiVst3 {
    /// Release the notes of the previous stream once the worker has moved on to
    /// a new one.
    fn follow_stream(&mut self, context: &mut impl ProcessContext<Self>) {
        let shared_stream = self.shared.active_stream.load(Ordering::Acquire);
        let shared_voices = self
            .shared
            .voice_count
            .load(Ordering::Acquire)
            .clamp(1, MAX_VOICES as u8);
        if shared_stream != self.active_stream || shared_voices != self.active_voice_count {
            cancel_voices(
                context,
                0,
                &mut self.active_voices,
                self.last_output_channel,
            );
            if shared_stream != self.active_stream {
                self.loop_shift = 0;
            }
            self.active_stream = shared_stream;
            self.active_voice_count = shared_voices;
        }
    }

    /// Where the render clock meets the generator's ticks, worked out once per
    /// generator session.
    fn render_origin(&mut self, start: u64, host_start: u64, rate: f64) -> (u64, u64) {
        let generation = self.shared.generation.load(Ordering::SeqCst);
        if generation != self.render_generation {
            self.render_generation = generation;
            self.render_origin = None;
        }
        let anchor = self.shared.anchor_samples.load(Ordering::Acquire);
        *self
            .render_origin
            .get_or_insert_with(|| (start, playhead_tick(host_start, anchor, rate)))
    }

    /// Emit every ring event due in `[start, end]`. This is called once during
    /// normal playback and repeatedly while an offline render waits for the
    /// worker; draining while waiting is what keeps the ring from deadlocking.
    #[allow(clippy::too_many_arguments)]
    fn emit_due_events(
        &mut self,
        context: &mut impl ProcessContext<Self>,
        start: u64,
        end: u64,
        samples: usize,
        origin_sample: i64,
        origin_tick: u64,
        rate: f64,
        output_base: u8,
    ) {
        if samples == 0 || origin_sample < 0 {
            return;
        }
        let active_stream = self.shared.active_stream.load(Ordering::Acquire);
        let last_timing = (samples - 1) as u64;
        while let Some(event) = self.shared.ring.peek() {
            if event.stream_id != active_stream {
                // Events from before a retrigger; the notes were already
                // released when the new stream was published.
                self.shared.ring.pop();
                continue;
            }
            let sample = tick_sample(origin_sample, origin_tick, event.tick, rate);
            if sample > end {
                // The ring is ordered by tick, so nothing else is due yet.
                break;
            }
            let timing = sample.saturating_sub(start).min(last_timing) as u32;

            // Each stacked voice has its own channel and polyphony table, but
            // all voices share the same tick timeline and stream ID.
            let voice_index = usize::from(event.voice).min(MAX_VOICES - 1);
            // Keys index 128-entry tables. The model only writes 0-127, but a
            // bad event must not panic the audio thread.
            let key = match event.kind {
                RingEventKind::NoteOn { key, .. } | RingEventKind::NoteOff { key, .. } => key,
                RingEventKind::Restart => 0,
            };
            if key > 127 {
                self.shared.ring.pop();
                continue;
            }
            let event_channel = Channel::Number(voice_channel_number(output_base, event.voice));

            match event.kind {
                RingEventKind::NoteOn {
                    key,
                    velocity,
                    voice,
                } => {
                    if context
                        .try_send_event(NoteEvent::NoteOn {
                            timing,
                            voice_id: VoiceID::ID(voice),
                            channel: event_channel,
                            key: Key::Number(key),
                            velocity: if velocity.is_finite() {
                                velocity.clamp(1.0 / 127.0, 1.0)
                            } else {
                                0.8
                            },
                        })
                        .is_ok()
                    {
                        self.shared.host_notes.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.shared.send_errors.fetch_add(1, Ordering::Relaxed);
                    }
                    self.active_voices[voice_index][usize::from(key)] = Some(voice);
                }
                RingEventKind::NoteOff { key, voice } => {
                    if context
                        .try_send_event(NoteEvent::NoteOff {
                            timing,
                            voice_id: VoiceID::ID(voice),
                            channel: event_channel,
                            key: Key::Number(key),
                            velocity: 0.0,
                        })
                        .is_err()
                    {
                        self.shared.send_errors.fetch_add(1, Ordering::Relaxed);
                    }
                    if self.active_voices[voice_index][usize::from(key)] == Some(voice) {
                        self.active_voices[voice_index][usize::from(key)] = None;
                    }
                }
                RingEventKind::Restart => {
                    cancel_voices(context, timing, &mut self.active_voices, output_base);
                }
            }
            self.shared.ring.pop();
        }
    }
}

impl SpMidiVst3 {
    fn record_input(&mut self, timing: u32, key: u8, velocity: u8) {
        if self.input_block_len < INPUT_PER_BLOCK && key <= 127 {
            self.input_block[self.input_block_len] = (timing, key, velocity);
            self.input_block_len += 1;
        }
    }

    /// Stamp this block's input notes with stream ticks and hand them to the
    /// worker. If the ring is full the notes are dropped; the audio thread
    /// never waits for the worker here.
    fn publish_input(
        &mut self,
        start: u64,
        end_tick: u64,
        origin_sample: i64,
        origin_tick: u64,
        rate: f64,
    ) {
        let generation = self.shared.generation.load(Ordering::Acquire);
        for &(timing, key, velocity) in &self.input_block[..self.input_block_len] {
            let sample = start.saturating_add(u64::from(timing));
            let tick = origin_tick.saturating_add(playhead_tick(sample, origin_sample, rate));
            let _ = self.shared.input.push(InputEvent {
                generation,
                tick,
                key,
                velocity,
            });
        }
        self.input_block_len = 0;
        self.shared
            .heard_generation
            .store(generation, Ordering::Release);
        self.shared
            .heard_tick
            .store(end_tick as i64, Ordering::Release);
    }

    /// Stop the generator thread, if one is running, and wait for it.
    fn stop_worker(&mut self) {
        if let Some(handle) = self.worker.take() {
            self.shared.stop.store(true, Ordering::SeqCst);
            let _ = handle.join();
        }
    }
}

/// A host can drop the plugin without deactivating it. Without this the worker
/// would keep running, and holding its model, after the plugin had gone.
impl Drop for SpMidiVst3 {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

impl Plugin for SpMidiVst3 {
    const NAME: &'static str = "Stochastic Parrot";
    const VENDOR: &'static str = "danja";
    const URL: &'static str = "https://github.com/danja/sp-midi";
    const EMAIL: &'static str = "";

    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    // Some hosts refuse MIDI-only plugins; keep a silent stereo pair for
    // compatibility while all useful output goes to the MIDI port.
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::Basic;
    const MIDI_OUTPUT: MidiConfig = MidiConfig::Basic;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type Editor = EguiEditor<SpMidiEditor>;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        create_egui_editor(
            self.editor_state.clone(),
            self.repaint_notifier.clone(),
            EguiNiceSettings::new().with_resize_hint(RESIZE_HINT),
            self.initial_editor.take().unwrap(),
        )
    }

    fn activate(
        &mut self,
        _layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl ActivateContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        self.playhead = 0;
        self.active_stream = 0;
        self.active_voices = [[None; 128]; MAX_VOICES];
        self.active_voice_count = 1;
        self.thru_active = [false; 128];
        self.last_input_channel = channel_number(self.params.input_channel.value());
        self.last_output_channel = channel_number(self.params.output_channel.value());
        self.transport_was_playing = false;
        self.transport_was_sync = false;
        self.transport_last_beats = None;
        self.last_pos_samples = None;
        self.last_process_time = None;
        self.render_playhead = 0;
        self.render_origin = None;
        self.host_offline = buffer_config.process_mode == ProcessMode::Offline;
        // A host may activate again without deactivating first. The old worker
        // has to stop before the reset: two workers would both write to the
        // single-producer ring, and the reset clears the ring under it.
        self.stop_worker();
        // Diagnostics are intentionally not cleared: REAPER can activate the
        // plugin again after a render, which would otherwise erase all evidence.
        self.shared.reset();
        let shared = self.shared.clone();
        let params = self.params.clone();
        let sample_rate = buffer_config.sample_rate;
        let editor_state = self.editor_state.clone();
        let repaint = self.repaint_notifier.clone();
        self.worker = Some(
            match thread::Builder::new()
                .name("sp-midi-generator".to_string())
                .spawn(move || {
                    generation_worker(shared, params, sample_rate, editor_state, repaint)
                }) {
                Ok(handle) => handle,
                Err(error) => {
                    eprintln!("sp-midi: could not start generator thread: {error}");
                    return false;
                }
            },
        );
        true
    }

    fn deactivate(&mut self) {
        self.stop_worker();
        self.shared.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let samples = buffer.samples();
        let midi_trigger = self.params.midi_trigger.value();
        let midi_thru = self.params.midi_thru.value();
        let input_channel = channel_number(self.params.input_channel.value());
        let output_base = channel_number(self.params.output_channel.value());
        let output_channel = Channel::Number(output_base);
        let gate = self.params.velocity_gate.value();
        let accompany = self.params.accompany_setting().period();
        // Accompany listens to the same notes as Follow Input.
        let follow_input = self.params.follow_input.value() || accompany.is_some();
        self.input_block_len = 0;

        // Retrieving or changing a channel must not leave notes ringing on the
        // previous channel, so release them before applying the new routing.
        if output_base != self.last_output_channel {
            cancel_voices(
                context,
                0,
                &mut self.active_voices,
                self.last_output_channel,
            );
            cancel_thru_voices(
                context,
                Channel::Number(self.last_output_channel),
                &mut self.thru_active,
            );
            self.last_output_channel = output_base;
        }
        if input_channel != self.last_input_channel {
            cancel_thru_voices(context, output_channel, &mut self.thru_active);
            self.last_input_channel = input_channel;
        }

        // The worker restarts all stacked voices together. Cancel notes from
        // the previous session before consuming events from the new stream.
        self.follow_stream(context);

        // Publish the transport once per buffer. Standalone mode is treated as
        // free-running so the embedded model still plays without a DAW.
        let wall_now = Instant::now();
        let (
            host_playing,
            generation_on,
            tempo,
            beats,
            bar_start,
            pos_samples,
            sync_active,
            offline,
        ) = {
            let transport = context.transport();
            let beats = transport.pos_beats();
            let pos_samples = transport.pos_samples();
            let host_playing = transport.playing;
            let sync_active = self.params.transport_sync.value()
                && context.plugin_api() != PluginApi::Standalone
                && transport.tempo.is_some()
                && beats.is_some();

            // REAPER's render calls are not reliably marked by a playing flag,
            // BBT, or sample position. Detect them from process calls arriving
            // much faster than the audio they represent, an unusually large
            // buffer, or a stopped transport whose sample position advances.
            // This is recomputed every block and never latched, so playback
            // cannot inherit the blocking render path.
            let pos_delta = match (self.last_pos_samples, pos_samples) {
                (Some(previous), Some(current)) => Some(current.saturating_sub(previous)),
                _ => None,
            };
            let advancing_while_stopped = !host_playing && pos_delta.is_some_and(|delta| delta > 0);
            let pos_advancing_by_block = pos_delta.is_some_and(|delta| delta >= samples as i64);
            let beats_frozen = matches!(
                (self.transport_last_beats, beats),
                (Some(previous), Some(current)) if (current - previous).abs() <= f64::EPSILON
            );
            let host_clock_stalled = pos_delta == Some(0) || beats_frozen;
            let block_seconds = samples as f64 / self.sample_rate as f64;
            let faster_than_realtime = self.last_process_time.is_some_and(|previous| {
                let elapsed = wall_now.duration_since(previous).as_secs_f64();
                block_seconds > 0.0 && elapsed < block_seconds * 0.5
            });
            let large_buffer = block_seconds >= 0.25;
            let render_pacing = faster_than_realtime || large_buffer;
            let offline = sync_active
                && ((!host_playing && (advancing_while_stopped || render_pacing))
                    || (host_playing
                        && render_pacing
                        && (pos_advancing_by_block || host_clock_stalled)));

            (
                host_playing,
                generation_active(host_playing, offline),
                transport.tempo,
                beats,
                transport.bar_start_pos_beats(),
                pos_samples,
                sync_active,
                offline,
            )
        };
        self.last_pos_samples = pos_samples;
        self.last_process_time = Some(wall_now);
        self.shared.sync_active.store(sync_active, Ordering::SeqCst);
        self.shared.playing.store(generation_on, Ordering::SeqCst);
        self.shared.offline.store(offline, Ordering::SeqCst);
        if let Some(tempo) = tempo {
            store_f64(&self.shared.tempo, tempo);
        }
        if let Some(beats) = beats {
            store_f64(&self.shared.pos_beats, beats);
        }
        if let Some(bar_start) = bar_start {
            store_f64(&self.shared.bar_start_beats, bar_start);
        }
        if let Some(samples) = pos_samples {
            self.shared.pos_samples.store(samples, Ordering::SeqCst);
        }
        // A DAW looping over what the band plays along with: carry straight on, as a
        // restart would make every first beat late.
        let block_beats =
            samples as f64 / f64::from(self.sample_rate) * tempo.unwrap_or(120.0) / 60.0;
        let jumped = match (accompany, self.transport_last_beats, beats) {
            (Some(period), Some(last), Some(now)) if sync_active && host_playing && !offline => {
                accompany::seamless_jump(now - last - self.last_block_beats, period, block_beats)
            }
            _ => None,
        };
        self.last_block_beats = block_beats;
        if let Some(beats) = jumped {
            let samples_per_beat = f64::from(self.sample_rate) * 60.0 / tempo.unwrap_or(120.0);
            self.loop_shift -= (beats * samples_per_beat).round() as i64;
        }
        // Render detection must not look like a transport start: the generator
        // keeps its current stream and tick timeline into the render.
        if sync_active
            && jumped.is_none()
            && transport_restarted(
                self.transport_was_sync,
                self.transport_was_playing,
                host_playing,
                self.transport_last_beats,
                beats,
            )
        {
            self.shared
                .transport_revision
                .fetch_add(1, Ordering::SeqCst);
            self.shared.generated_through.store(-1, Ordering::SeqCst);
        }
        self.transport_was_sync = sync_active;
        self.transport_was_playing = host_playing;
        self.transport_last_beats = if sync_active && host_playing {
            beats
        } else {
            None
        };

        while let Some(event) = context.next_event() {
            match event {
                NoteEvent::NoteOn {
                    timing,
                    channel,
                    key,
                    velocity,
                    ..
                } => {
                    let key_num = key.number().unwrap_or(60);
                    let vel_i32 = (velocity * 127.0).round() as i32;
                    let from_selected_channel = channel_matches(channel, input_channel);
                    if from_selected_channel && midi_trigger && vel_i32 >= gate {
                        self.shared.trigger(key_num, velocity);
                    }
                    if from_selected_channel && follow_input && vel_i32 >= gate {
                        self.record_input(timing, key_num, vel_i32.clamp(1, 127) as u8);
                    }
                    if from_selected_channel && midi_thru && velocity > 0.0 {
                        let voice = VoiceID::ID(-1 - i32::from(key_num));
                        let _ = context.try_send_event(NoteEvent::NoteOn {
                            timing,
                            voice_id: voice,
                            channel: output_channel,
                            key: Key::Number(key_num),
                            velocity,
                        });
                        self.thru_active[usize::from(key_num)] = true;
                    }
                }
                NoteEvent::NoteOff {
                    timing,
                    channel,
                    key,
                    ..
                } => {
                    let key_num = key.number().unwrap_or(60);
                    if follow_input && channel_matches(channel, input_channel) {
                        self.record_input(timing, key_num, 0);
                    }
                    if channel_matches(channel, input_channel)
                        && self.thru_active[usize::from(key_num)]
                    {
                        let voice = VoiceID::ID(-1 - i32::from(key_num));
                        let _ = context.try_send_event(NoteEvent::NoteOff {
                            timing,
                            voice_id: voice,
                            channel: output_channel,
                            key: Key::Number(key_num),
                            velocity: 0.0,
                        });
                        self.thru_active[usize::from(key_num)] = false;
                    }
                }
                _ => {}
            }
        }

        if sync_active && !generation_on {
            cancel_voices(context, 0, &mut self.active_voices, output_base);
            return ProcessStatus::KeepAlive;
        }

        if samples == 0 {
            return ProcessStatus::Normal;
        }
        let bpm = if sync_active {
            load_f64(&self.shared.tempo) as f32
        } else {
            self.params.tempo.value()
        };
        let rate = samples_per_tick(self.sample_rate, bpm);

        // During a render the host position can be frozen or run at many times
        // real time. Keep the generator's tick timeline, but restart the audible
        // sample timeline at frame 0 so events are spaced across the render
        // instead of being stamped at frame 0 with zero-length notes.
        let (start, end, mut end_tick, target_tick, mut origin_sample, mut origin_tick) = if offline
        {
            let host_start = pos_samples.unwrap_or(self.playhead as i64).max(0) as u64;
            let (origin_sample, origin_tick) =
                self.render_origin(self.render_playhead, host_start, rate);
            let start = self.render_playhead;
            self.render_playhead = start.saturating_add(samples as u64);
            self.playhead = self.render_playhead;
            let end = start.saturating_add(samples as u64);
            let horizon = end.saturating_add(lookahead_samples(
                self.sample_rate,
                self.params.lookahead.value(),
            ));
            (
                start,
                end,
                origin_tick.saturating_add(playhead_tick(end, origin_sample as i64, rate)),
                origin_tick.saturating_add(playhead_tick(horizon, origin_sample as i64, rate)),
                origin_sample as i64,
                origin_tick,
            )
        } else {
            self.render_origin = None;
            self.render_playhead = 0;
            let start = if sync_active {
                let position = self.shared.pos_samples.load(Ordering::Acquire);
                let host_start = position.saturating_add(self.loop_shift).max(0) as u64;
                self.playhead = host_start + samples as u64;
                host_start
            } else {
                let start = self.playhead;
                self.playhead = self.playhead.saturating_add(samples as u64);
                start
            };
            let end = start.saturating_add(samples as u64);
            let anchor = self.shared.anchor_samples.load(Ordering::Acquire);
            let horizon = end.saturating_add(lookahead_samples(
                self.sample_rate,
                self.params.lookahead.value(),
            ));
            (
                start,
                end,
                playhead_tick(end, anchor, rate),
                playhead_tick(horizon, anchor, rate),
                anchor,
                0,
            )
        };
        self.shared.playhead.store(self.playhead, Ordering::Release);
        if follow_input {
            self.publish_input(start, end_tick, origin_sample, origin_tick, rate);
        }

        if !sync_active && self.shared.origin.load(Ordering::Acquire) < 0 {
            return ProcessStatus::KeepAlive;
        }

        self.shared
            .target_tick
            .store(target_tick as i64, Ordering::SeqCst);

        // Offline renders can outrun inference by 10x or more. Unlike the old
        // push-based loop, the worker only generates to the tick we ask for and
        // the ring is drained on every wait iteration, so neither side can
        // block the other. Normal playback never takes this path.
        //
        // The wait has a limit. The host holds its locks meanwhile, and if the
        // worker is too slow or has died the audio thread must still return.
        if offline {
            let host_start = pos_samples.unwrap_or(start as i64).max(0) as u64;
            let limit = if self.host_offline {
                RENDER_WAIT
            } else {
                BURST_WAIT
            };
            let deadline = Instant::now() + limit;
            loop {
                // The worker may restart its stream while we wait. That moves
                // the anchor and clears the target, so follow it and ask again.
                // Waiting for the old target would never end.
                if self.shared.generation.load(Ordering::SeqCst) != self.render_generation {
                    self.follow_stream(context);
                    let (sample, tick) = self.render_origin(start, host_start, rate);
                    origin_sample = sample as i64;
                    origin_tick = tick;
                    end_tick = tick.saturating_add(playhead_tick(end, origin_sample, rate));
                    let horizon = end.saturating_add(lookahead_samples(
                        self.sample_rate,
                        self.params.lookahead.value(),
                    ));
                    let target = tick.saturating_add(playhead_tick(horizon, origin_sample, rate));
                    self.shared
                        .target_tick
                        .store(target as i64, Ordering::SeqCst);
                }
                if self.shared.generated_through.load(Ordering::SeqCst) >= end_tick as i64
                    || self.shared.stop.load(Ordering::SeqCst)
                    || Instant::now() >= deadline
                {
                    break;
                }
                self.emit_due_events(
                    context,
                    start,
                    end,
                    samples,
                    origin_sample,
                    origin_tick,
                    rate,
                    output_base,
                );
                thread::sleep(Duration::from_millis(1));
            }
        }
        self.emit_due_events(
            context,
            start,
            end,
            samples,
            origin_sample,
            origin_tick,
            rate,
            output_base,
        );

        ProcessStatus::KeepAlive
    }
}

impl ClapPlugin for SpMidiVst3 {
    const CLAP_ID: &'static str = "com.sp-midi.generator";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Generates MIDI notes from an embedded tiny transformer");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] =
        &[ClapFeature::Instrument, ClapFeature::NoteEffect];
}

impl Vst3Plugin for SpMidiVst3 {
    const VST3_CLASS_ID: [u8; 16] = *b"SPMIDI0000000000";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Instrument];
}

nice_export_clap!(SpMidiVst3);
nice_export_vst3!(SpMidiVst3);

#[cfg(test)]
mod tests {
    use super::*;
    use sp_midi::runtime::{sample_next_token, token_allowed, SamplingOptions};
    use sp_midi::tokens::{
        BOS_ID, DURATION_ID_START, NOTE_ID_START, PAD_ID, REST_ID, VELOCITY_ID_START, VOCAB_SIZE,
    };

    /// profile.ttl describes every parameter and nothing else.
    #[test]
    fn profile_lists_every_parameter() {
        let source = include_str!("lib.rs");
        let mut ids: Vec<&str> = source
            .lines()
            .skip_while(|line| !line.starts_with("struct PluginParams"))
            .take_while(|line| *line != "}")
            .filter_map(|line| line.trim().strip_prefix("#[id = \""))
            .filter_map(|rest| rest.split('"').next())
            .collect();
        let profile = include_str!("../profile.ttl");
        let mut symbols: Vec<&str> = profile
            .split("trn:symbol \"")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        ids.sort_unstable();
        symbols.sort_unstable();
        assert_eq!(ids.len(), 30);
        assert_eq!(ids, symbols);
    }

    /// Dropping the plugin, even without deactivating, stops its worker.
    #[test]
    fn dropping_the_plugin_stops_its_worker() {
        let mut plugin = SpMidiVst3::default();
        let shared = plugin.shared.clone();
        let finished = Arc::new(AtomicBool::new(false));
        let done = finished.clone();
        plugin.worker = Some(thread::spawn(move || {
            while !shared.stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(1));
            }
            done.store(true, Ordering::SeqCst);
        }));
        drop(plugin);
        assert!(finished.load(Ordering::SeqCst));
    }

    /// Stopping leaves no worker behind, and a second stop is harmless.
    #[test]
    fn stop_worker_joins_and_can_repeat() {
        let mut plugin = SpMidiVst3::default();
        let shared = plugin.shared.clone();
        plugin.worker = Some(thread::spawn(move || {
            while !shared.stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(1));
            }
        }));
        plugin.stop_worker();
        assert!(plugin.worker.is_none());
        plugin.stop_worker();
    }

    #[test]
    fn ring_preserves_order_and_reports_full() {
        let ring = EventRing::new();
        for tick in 0..RING_CAPACITY {
            assert!(ring.push(RingEvent {
                stream_id: 1,
                tick: tick as u64,
                voice: 0,
                kind: RingEventKind::Restart,
            }));
        }
        assert_eq!(ring.len(), RING_CAPACITY as u64);
        assert!(!ring.push(RingEvent {
            stream_id: 1,
            tick: 999,
            voice: 0,
            kind: RingEventKind::Restart,
        }));
        for tick in 0..RING_CAPACITY {
            assert_eq!(ring.pop().unwrap().tick, tick as u64);
        }
        assert!(ring.peek().is_none());
    }

    #[test]
    fn striking_a_held_key_ends_the_old_note_first() {
        let event = |tick, voice, on, key, id| PendingEvent {
            stream_id: 1,
            tick,
            voice,
            kind: if on {
                RingEventKind::NoteOn {
                    key,
                    velocity: 0.5,
                    voice: id,
                }
            } else {
                RingEventKind::NoteOff { key, voice: id }
            },
        };
        let mut events = vec![
            event(400, 0, false, 60, 1), // left over from an earlier chunk
            event(300, 1, false, 60, 2), // another voice
            event(200, 0, true, 60, 3),
            event(250, 0, false, 60, 3),
            event(210, 0, true, 64, 4),
            event(900, 0, false, 64, 4),
        ];
        release_struck_keys(&mut events);
        events.sort_by_key(|event| (event.tick, event.voice));
        let order: Vec<(u64, i32)> = events
            .iter()
            .map(|event| match event.kind {
                RingEventKind::NoteOn { voice, .. } => (event.tick, voice),
                RingEventKind::NoteOff { voice, .. } => (event.tick, -voice),
                RingEventKind::Restart => unreachable!(),
            })
            .collect();
        assert_eq!(
            order,
            [
                (200, -1),
                (200, 3),
                (210, 4),
                (250, -3),
                (300, -2),
                (900, -4)
            ]
        );
    }

    #[test]
    fn generation_active_includes_render() {
        assert!(!generation_active(false, false));
        assert!(generation_active(true, false));
        assert!(generation_active(false, true));
        assert!(generation_active(true, true));
    }

    #[test]
    fn diagnostics_survive_reset() {
        let shared = Shared::new();
        shared.notes_out.store(7, Ordering::SeqCst);
        shared.host_notes.store(3, Ordering::SeqCst);
        shared.reset();
        assert_eq!(shared.notes_out.load(Ordering::SeqCst), 7);
        assert_eq!(shared.host_notes.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn trigger_keeps_progress_and_stream_timeline() {
        let shared = Shared::new();
        shared.generated_through.store(42, Ordering::SeqCst);
        shared.origin.store(99, Ordering::SeqCst);
        shared.trigger(60, 0.8);
        assert_eq!(shared.generated_through.load(Ordering::SeqCst), 42);
        assert_eq!(shared.origin.load(Ordering::SeqCst), 99);

        let format = PlayFormat::new(&Default::default()).unwrap();
        let mut streams = vec![StreamState::new(&format)];
        let mut events = Vec::new();
        streams[0]
            .decoder
            .borrow_mut()
            .push(NOTE_ID_START, &mut events);
        streams[0]
            .decoder
            .borrow_mut()
            .push(VELOCITY_ID_START + 4, &mut events);
        streams[0]
            .decoder
            .borrow_mut()
            .push(DURATION_ID_START + 3, &mut events);
        let before = streams[0].global_tick();
        seed_streams(&format, &mut streams, Some((60, 100)));
        assert_eq!(streams[0].global_tick(), before);
        assert_eq!(streams[0].prompt[1], NOTE_ID_START + 60);
    }

    #[test]
    fn channels_are_one_based_and_wildcards_pass() {
        assert_eq!(channel_number(1), 0);
        assert_eq!(channel_number(16), 15);
        assert_eq!(channel_number(0), 0);
        assert_eq!(channel_number(17), 15);
        assert!(channel_matches(Channel::Wildcard, 0));
        assert!(channel_matches(Channel::Number(0), 0));
        assert!(!channel_matches(Channel::Number(1), 0));
    }

    #[test]
    fn voice_stack_uses_consecutive_wrapping_channels() {
        assert_eq!(voice_channel_number(0, 0), 0);
        assert_eq!(voice_channel_number(0, 3), 3);
        assert_eq!(voice_channel_number(14, 0), 14);
        assert_eq!(voice_channel_number(14, 1), 15);
        assert_eq!(voice_channel_number(14, 2), 0);
        assert_eq!(voice_channel_number(14, 3), 1);
    }

    #[test]
    fn sampler_grammar_requires_note_velocity_duration_triples() {
        assert!(token_allowed(BOS_ID, NOTE_ID_START));
        assert!(token_allowed(BOS_ID, REST_ID));
        assert!(token_allowed(NOTE_ID_START, VELOCITY_ID_START));
        assert!(!token_allowed(NOTE_ID_START, DURATION_ID_START));
        assert!(token_allowed(VELOCITY_ID_START, DURATION_ID_START));
        assert!(token_allowed(REST_ID, DURATION_ID_START));
        assert!(!token_allowed(NOTE_ID_START, NOTE_ID_START));
        assert!(token_allowed(DURATION_ID_START, NOTE_ID_START));
        assert!(!token_allowed(DURATION_ID_START, DURATION_ID_START));
        assert!(!token_allowed(BOS_ID, PAD_ID));
        assert!(!token_allowed(BOS_ID, VOCAB_SIZE));
    }

    #[test]
    fn sampler_respects_top_k_and_repetition_penalty() {
        let counts = [0u32; VOCAB_SIZE];
        let options = SamplingOptions {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
        };
        let mut logits = vec![f32::NEG_INFINITY; VOCAB_SIZE];
        logits[NOTE_ID_START] = 5.0;
        logits[NOTE_ID_START + 1] = 4.0;
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..16 {
            assert_eq!(
                sample_next_token(&mut rng, &logits, BOS_ID, &counts, options),
                NOTE_ID_START
            );
        }

        let mut counts = [0u32; VOCAB_SIZE];
        counts[NOTE_ID_START] = 20;
        let options = SamplingOptions {
            repetition_penalty: 1.5,
            top_k: 0,
            ..options
        };
        logits[NOTE_ID_START + 1] = 5.0;
        assert_eq!(
            sample_next_token(&mut rng, &logits, BOS_ID, &counts, options),
            NOTE_ID_START + 1
        );
    }

    #[test]
    fn sample_timeline_is_independent_of_stale_bbt() {
        // 96 ticks = one quarter note, 24_000 samples at 120 BPM / 48 kHz.
        let rate = samples_per_tick(48_000.0, 120.0);
        assert_eq!(rate, 250.0);
        assert_eq!(tick_sample(0, 0, 96, rate), 24_000);
        assert_eq!(tick_sample(48_000, 0, 96, rate), 72_000);
        assert_eq!(playhead_tick(24_000, 0, rate), 96);
        assert_eq!(playhead_tick(24_000, 48_000, rate), 0);
    }

    #[test]
    fn render_keeps_tick_timeline_when_restarting_sample_clock() {
        // The render begins on the stream's tick 192, but at its own frame 0.
        let rate = samples_per_tick(48_000.0, 120.0);
        let (origin_sample, origin_tick) = (0u64, 192u64);
        assert_eq!(tick_sample(origin_sample as i64, origin_tick, 192, rate), 0);
        assert_eq!(
            tick_sample(origin_sample as i64, origin_tick, 288, rate),
            24_000
        );
        assert_eq!(
            origin_tick + playhead_tick(24_000, origin_sample as i64, rate),
            288
        );
    }

    #[test]
    fn transport_restart_detects_start_and_locates() {
        assert!(transport_restarted(false, false, false, None, None));
        assert!(transport_restarted(true, false, true, None, Some(0.0)));
        assert!(transport_restarted(true, true, true, Some(8.0), Some(0.0)));
        assert!(transport_restarted(true, true, true, Some(0.0), Some(8.0)));
        assert!(!transport_restarted(
            true,
            true,
            true,
            Some(8.0),
            Some(8.25)
        ));
    }

    #[test]
    fn every_model_choice_loads_and_generates() {
        let choices = PartChoice::ALL
            .into_iter()
            .flat_map(|part| ModelChoice::ALL.map(|model| Choice { part, model }));
        for choice in choices {
            let mut model = choice.load().expect("embedded model");
            let mut rng = StdRng::seed_from_u64(model.config().seed);
            let tokens = model
                .infer_with_sampler(&mut rng, &[BOS_ID], 8, |_| {}, |_, _| BOS_ID)
                .expect("generation");
            assert_eq!(tokens.len(), 9, "{}", choice.label());
        }
    }
}
