//! Self-contained sp-midi instrument: an embedded checkpoint generates notes on
//! a background thread and the audio callback emits them sample-accurately.
//!
//! The model is built *inside* the worker thread because femtoGPT's `CpuGraph`
//! contains non-`Send` function objects. Only the lock-free event ring and a few
//! atomics cross the thread boundary, so `process()` never allocates or blocks.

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
use sp_midi::runtime::{model_from_bytes, MusicEventKind, StreamingDecoder};
use sp_midi::tokens::{BOS_ID, DURATION_ID_START, DURATION_TICKS, EOS_ID, NOTE_ID_START};
use std::cell::UnsafeCell;
use std::cell::{Cell, RefCell};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

// The stripped inference checkpoint is checked into the plugin crate, so the
// plugin builds even though `data/` is gitignored. Regenerate it with:
//   sp-midi strip-checkpoint --input <run>/best.bin \
//     --output plugin/sp-midi-vst3/assets/model.bin
const CHECKPOINT: &[u8] = include_bytes!("../assets/model.bin");
const CONFIG: &str = include_str!("../assets/model.json");

const TICKS_PER_QUARTER: f64 = 96.0;
const CHUNK_TOKENS_DEFAULT: usize = 64;
const RING_CAPACITY: usize = 4096;
const NO_TRIGGER: u8 = u8::MAX;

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

const MIN_WINDOW_SIZE: LogicalSize<f32> = LogicalSize::new(380.0, 640.0);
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
    kind: RingEventKind,
}

/// An event decoded during one inference chunk, before it is ordered and queued.
#[derive(Clone, Copy, Debug)]
struct PendingEvent {
    stream_id: u32,
    tick: u64,
    kind: RingEventKind,
}

/// A single-producer/single-consumer ring with monotonic sequence numbers. The
/// worker may push while the audio callback peeks or pops; no locks or heap
/// operations are involved.
struct Ring {
    slots: UnsafeCell<[MaybeUninit<RingEvent>; RING_CAPACITY]>,
    head: AtomicU64,
    tail: AtomicU64,
}

// Safety: only the worker touches `tail` and only the audio callback touches
// `head`; accesses to the slots are ordered by the head/tail atomics.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

impl Ring {
    fn new() -> Self {
        Self {
            slots: UnsafeCell::new([const { MaybeUninit::uninit() }; RING_CAPACITY]),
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

    fn push(&self, event: RingEvent) -> bool {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail - self.head.load(Ordering::Acquire) >= RING_CAPACITY as u64 {
            return false;
        }
        // Safety: the slot at `tail % CAP` is currently unused.
        unsafe {
            (*self.slots.get())[(tail % RING_CAPACITY as u64) as usize].write(event);
        }
        self.tail.store(tail + 1, Ordering::Release);
        true
    }

    fn peek(&self) -> Option<RingEvent> {
        let head = self.head.load(Ordering::Relaxed);
        if head == self.tail.load(Ordering::Acquire) {
            return None;
        }
        // Safety: the slot is initialized before `tail` was released.
        Some(unsafe {
            (*self.slots.get())[(head % RING_CAPACITY as u64) as usize].assume_init_read()
        })
    }

    fn pop(&self) -> Option<RingEvent> {
        let event = self.peek()?;
        self.head
            .store(self.head.load(Ordering::Relaxed) + 1, Ordering::Release);
        Some(event)
    }
}

struct Shared {
    ring: Ring,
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
    /// Counts for the editor's status strip.
    triggers: AtomicU64,
    notes_out: AtomicU64,
    /// Stream ID currently expected by the audio callback.
    active_stream: AtomicU32,
    /// Host transport state published by the audio callback. `sync_active` is
    /// false for free-running mode and for hosts without usable BBT info.
    playing: AtomicBool,
    sync_active: AtomicBool,
    /// f64 values stored as bits so no atomics need to be allocated on the
    /// audio thread.
    tempo: AtomicU64,
    pos_beats: AtomicU64,
    bar_start_beats: AtomicU64,
    anchor_beats: AtomicU64,
    pos_samples: AtomicI64,
    /// Incremented on transport start, loop, and locate so the worker can start
    /// a fresh stream aligned to the new BBT position.
    transport_revision: AtomicU64,
    stop: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        let shared = Self {
            ring: Ring::new(),
            playhead: AtomicU64::new(0),
            origin: AtomicI64::new(-1),
            control: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            trigger_pitch: AtomicU8::new(NO_TRIGGER),
            trigger_velocity: AtomicU8::new(0),
            triggers: AtomicU64::new(0),
            notes_out: AtomicU64::new(0),
            active_stream: AtomicU32::new(0),
            playing: AtomicBool::new(false),
            sync_active: AtomicBool::new(false),
            tempo: AtomicU64::new(0.0f64.to_bits()),
            pos_beats: AtomicU64::new(0.0f64.to_bits()),
            bar_start_beats: AtomicU64::new(0.0f64.to_bits()),
            anchor_beats: AtomicU64::new(0.0f64.to_bits()),
            pos_samples: AtomicI64::new(0),
            transport_revision: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        };
        shared.reset();
        shared
    }

    fn reset(&self) {
        self.ring.clear();
        self.playhead.store(0, Ordering::SeqCst);
        self.origin.store(-1, Ordering::SeqCst);
        self.control.store(0, Ordering::SeqCst);
        self.generation.store(0, Ordering::SeqCst);
        self.trigger_pitch.store(NO_TRIGGER, Ordering::SeqCst);
        self.trigger_velocity.store(0, Ordering::SeqCst);
        self.triggers.store(0, Ordering::SeqCst);
        self.notes_out.store(0, Ordering::SeqCst);
        self.active_stream.store(0, Ordering::SeqCst);
        self.playing.store(false, Ordering::SeqCst);
        self.sync_active.store(false, Ordering::SeqCst);
        self.tempo.store(120.0f64.to_bits(), Ordering::SeqCst);
        self.pos_beats.store(0.0f64.to_bits(), Ordering::SeqCst);
        self.bar_start_beats
            .store(0.0f64.to_bits(), Ordering::SeqCst);
        self.anchor_beats.store(0.0f64.to_bits(), Ordering::SeqCst);
        self.pos_samples.store(0, Ordering::SeqCst);
        self.transport_revision.store(0, Ordering::SeqCst);
        self.stop.store(false, Ordering::SeqCst);
    }

    /// Queue a host note as the next prompt seed. The audio callback calls this
    /// only when MIDI triggering is enabled and the note passes the gate.
    fn trigger(&self, key: u8, velocity: f32) {
        self.trigger_pitch.store(key.min(127), Ordering::SeqCst);
        self.trigger_velocity.store(
            (velocity.clamp(0.0, 1.0) * 127.0).round() as u8,
            Ordering::SeqCst,
        );
        self.triggers.fetch_add(1, Ordering::Relaxed);
        self.control.fetch_add(1, Ordering::SeqCst);
        self.origin.store(-1, Ordering::SeqCst);
    }
}

#[derive(Params)]
struct PluginParams {
    #[id = "transport_sync"]
    transport_sync: BoolParam,
    #[id = "tempo"]
    tempo: FloatParam,
    #[id = "temperature"]
    temperature: FloatParam,
    #[id = "midi_trigger"]
    midi_trigger: BoolParam,
    #[id = "midi_thru"]
    midi_thru: BoolParam,
    #[id = "input_channel"]
    input_channel: IntParam,
    #[id = "output_channel"]
    output_channel: IntParam,
    #[id = "self_feedback"]
    self_feedback: BoolParam,
    #[id = "velocity"]
    velocity: FloatParam,
    #[id = "velocity_gate"]
    velocity_gate: IntParam,
    #[id = "chunk_size"]
    chunk_size: IntParam,
    #[id = "lookahead"]
    lookahead: FloatParam,
    #[id = "seed"]
    seed: IntParam,
}

impl Default for PluginParams {
    fn default() -> Self {
        Self {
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
                0.95,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_unit(" CDF")
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            midi_trigger: BoolParam::new("MIDI Trigger", true),
            midi_thru: BoolParam::new("MIDI Thru", false),
            input_channel: IntParam::new("Input Channel", 1, IntRange::Linear { min: 1, max: 16 }),
            output_channel: IntParam::new(
                "Output Channel",
                1,
                IntRange::Linear { min: 1, max: 16 },
            ),
            self_feedback: BoolParam::new("Self Feedback", true),
            velocity: FloatParam::new("Velocity", 0.8, FloatRange::Linear { min: 0.0, max: 1.0 })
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
        }
    }
}

fn samples_per_tick(sample_rate: f32, bpm: f32) -> f64 {
    f64::from(sample_rate) * 60.0 / (f64::from(bpm.max(1.0)) * TICKS_PER_QUARTER)
}

fn lookahead_samples(sample_rate: f32, lookahead_s: f32) -> u64 {
    (f64::from(lookahead_s.clamp(0.05, 1.0)) * f64::from(sample_rate)).round() as u64
}

/// Map an incoming note's velocity to one of the middle duration buckets. This
/// gives the minimal harness a musically useful `N<key> D<bucket>` prompt seed
/// without letting velocity-127 notes become four-beat drones.
fn duration_index_from_velocity(velocity: u8) -> usize {
    (1 + usize::from(velocity) * 10 / 127).min(DURATION_TICKS.len() - 1)
}

/// Decoder, prompt and scheduler identifiers for one in-flight stream.
struct StreamState {
    decoder: RefCell<StreamingDecoder>,
    prompt: Vec<usize>,
    stream_id: u32,
    next_voice: i32,
}

impl StreamState {
    fn new() -> Self {
        Self {
            decoder: RefCell::new(StreamingDecoder::new()),
            prompt: vec![BOS_ID],
            stream_id: 0,
            next_voice: 0,
        }
    }

    /// Start a fresh stream. Passing `seed_note` encodes a host NoteOn as the
    /// first note of the prompt; `None` starts from `<BOS>` alone.
    fn restart(
        &mut self,
        shared: &Shared,
        sample_rate: f32,
        lookahead_s: f32,
        seed_note: Option<(u8, u8)>,
    ) {
        self.decoder.replace(StreamingDecoder::new());
        self.prompt = vec![BOS_ID];
        if let Some((key, velocity)) = seed_note {
            self.prompt.push(NOTE_ID_START + usize::from(key.min(127)));
            self.prompt
                .push(DURATION_ID_START + duration_index_from_velocity(velocity));
        }
        self.stream_id = self.stream_id.wrapping_add(1);
        self.next_voice = self.next_voice.wrapping_add(1);
        shared.active_stream.store(self.stream_id, Ordering::SeqCst);
        shared.origin.store(
            (shared.playhead.load(Ordering::SeqCst) + lookahead_samples(sample_rate, lookahead_s))
                as i64,
            Ordering::SeqCst,
        );
        let anchor = if shared.sync_active.load(Ordering::SeqCst) {
            load_f64(&shared.bar_start_beats)
        } else {
            0.0
        };
        store_f64(&shared.anchor_beats, anchor);
        shared.generation.fetch_add(1, Ordering::SeqCst);
    }
}

fn cancel_voices(
    context: &mut impl ProcessContext<SpMidiVst3>,
    timing: u32,
    voices: &mut [Option<i32>; 128],
    channel: Channel,
) {
    for (key, voice) in voices.iter_mut().enumerate() {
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

fn generation_worker(
    shared: Arc<Shared>,
    params: Arc<PluginParams>,
    sample_rate: f32,
    editor_state: Arc<EguiEditorState>,
    repaint: RepaintNotifier,
) {
    let (mut model, config) = match model_from_bytes(CHECKPOINT, CONFIG) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("sp-midi: could not load embedded checkpoint: {error:#}");
            return;
        }
    };
    eprintln!(
        "sp-midi: generator ready ({} tokens context, {} layers)",
        config.num_tokens, config.num_layers
    );

    let mut seed = params.seed.value() as u64;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut stream = StreamState::new();
    let mut last_control = shared.control.load(Ordering::SeqCst);
    let mut last_transport_revision = shared.transport_revision.load(Ordering::SeqCst);

    stream.restart(&shared, sample_rate, params.lookahead.value(), None);

    while !shared.stop.load(Ordering::SeqCst) {
        let new_seed = params.seed.value() as u64;
        let seed_changed = new_seed != seed;
        if seed_changed {
            seed = new_seed;
            rng = StdRng::seed_from_u64(seed);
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

        if seed_changed || control_changed || revision_changed {
            let seed_note = if revision_changed || !params.midi_trigger.value() {
                None
            } else {
                let pitch = shared.trigger_pitch.load(Ordering::SeqCst);
                let velocity = shared.trigger_velocity.load(Ordering::SeqCst);
                (pitch != NO_TRIGGER).then_some((pitch, velocity))
            };
            stream.restart(&shared, sample_rate, params.lookahead.value(), seed_note);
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

        // `infer` replays the prompt through its callback; those tokens belong
        // to the previous chunk and must not be decoded a second time.
        let skip = Cell::new(stream.prompt.len());
        let initial_stream = stream.stream_id;
        let sid = Cell::new(stream.stream_id);
        let voice = Cell::new(stream.next_voice);
        let saw_eos = Cell::new(false);
        let abort = Cell::new(false);
        let pending: RefCell<Vec<PendingEvent>> = RefCell::new(Vec::new());
        let base_generation = shared.generation.load(Ordering::SeqCst);
        let temperature = params.temperature.value().clamp(0.0, 1.0);
        let bpm = params.tempo.value();
        let lookahead_s = params.lookahead.value();
        let chunk_size = params.chunk_size.value().clamp(16, 128) as usize;
        let velocity = params.velocity.value().clamp(0.0, 1.0);

        let generated =
            match model.infer(&mut rng, &stream.prompt, chunk_size, temperature, |token| {
                if abort.get() || shared.generation.load(Ordering::SeqCst) != base_generation {
                    abort.set(true);
                    return;
                }
                if skip.get() > 0 {
                    skip.set(skip.get() - 1);
                    return;
                }

                let mut events = Vec::new();
                stream.decoder.borrow_mut().push(token, &mut events);
                let current_sid = sid.get();
                for event in events {
                    let kind = match event.kind {
                        MusicEventKind::NoteOn { pitch, .. } => {
                            let id = voice.get();
                            voice.set(id.wrapping_add(1));
                            RingEventKind::NoteOn {
                                key: pitch,
                                velocity,
                                voice: id,
                            }
                        }
                        MusicEventKind::NoteOff { pitch } => RingEventKind::NoteOff {
                            key: pitch,
                            voice: previous_voice(pitch, &voice),
                        },
                        MusicEventKind::Restart => RingEventKind::Restart,
                    };
                    pending.borrow_mut().push(PendingEvent {
                        stream_id: current_sid,
                        tick: event.tick,
                        kind,
                    });
                }

                if token == EOS_ID {
                    saw_eos.set(true);
                    sid.set(current_sid.wrapping_add(1));
                }
            }) {
                Ok(tokens) => tokens,
                Err(error) => {
                    eprintln!("sp-midi: generation failed: {error}");
                    break;
                }
            };

        if abort.get() {
            continue;
        }

        // Overlapping notes can produce a note-off after a later note-on.
        // Sorting by `(stream, tick)` before queueing keeps the ring ordered,
        // which lets the audio callback stop at the first event that is not
        // yet due.
        let mut pending = pending.into_inner();
        pending.sort_by_key(|event| (event.stream_id, event.tick));
        let mut queued_stream = None;
        for event in pending {
            if shared.generation.load(Ordering::SeqCst) != base_generation {
                break;
            }
            if queued_stream != Some(event.stream_id) {
                if event.stream_id != initial_stream && shared.sync_active.load(Ordering::SeqCst) {
                    // `<EOS>` started a new stream; align its tick zero to the
                    // transport's current bar start.
                    store_f64(&shared.anchor_beats, load_f64(&shared.bar_start_beats));
                }
                queued_stream = Some(event.stream_id);
                shared
                    .active_stream
                    .store(event.stream_id, Ordering::SeqCst);
                shared.origin.store(
                    (shared.playhead.load(Ordering::SeqCst)
                        + lookahead_samples(sample_rate, lookahead_s)) as i64,
                    Ordering::SeqCst,
                );
            }

            // Pace generation to playback: never queue notes further than the
            // lookahead ahead of the audio thread.
            loop {
                if shared.stop.load(Ordering::SeqCst)
                    || shared.generation.load(Ordering::SeqCst) != base_generation
                    || (shared.sync_active.load(Ordering::SeqCst)
                        && !shared.playing.load(Ordering::SeqCst))
                {
                    break;
                }
                if shared.sync_active.load(Ordering::SeqCst) {
                    let anchor = load_f64(&shared.anchor_beats);
                    let due_beats = anchor + event.tick as f64 / TICKS_PER_QUARTER;
                    let tempo = load_f64(&shared.tempo).max(1.0);
                    let lookahead_beats = f64::from(lookahead_s) * tempo / 60.0;
                    if due_beats - load_f64(&shared.pos_beats) <= lookahead_beats {
                        break;
                    }
                } else {
                    let origin = shared.origin.load(Ordering::SeqCst);
                    if origin >= 0 {
                        let playhead = shared.playhead.load(Ordering::SeqCst);
                        let due = (origin as u64).saturating_add(
                            (event.tick as f64 * samples_per_tick(sample_rate, bpm)).round() as u64,
                        );
                        if due.saturating_sub(playhead)
                            <= lookahead_samples(sample_rate, lookahead_s)
                        {
                            break;
                        }
                    }
                }
                thread::sleep(Duration::from_millis(2));
            }
            if shared.generation.load(Ordering::SeqCst) != base_generation {
                break;
            }

            if matches!(event.kind, RingEventKind::NoteOn { .. }) {
                shared.notes_out.fetch_add(1, Ordering::Relaxed);
            }
            let ring_event = RingEvent {
                stream_id: event.stream_id,
                tick: event.tick,
                kind: event.kind,
            };
            while !shared.ring.push(ring_event) {
                if shared.stop.load(Ordering::SeqCst)
                    || shared.generation.load(Ordering::SeqCst) != base_generation
                    || (shared.sync_active.load(Ordering::SeqCst)
                        && !shared.playing.load(Ordering::SeqCst))
                {
                    break;
                }
                thread::sleep(Duration::from_millis(2));
            }
        }

        stream.stream_id = sid.get();
        stream.next_voice = voice.get();
        stream.prompt = if saw_eos.get() || !params.self_feedback.value() {
            vec![BOS_ID]
        } else {
            let from = generated.len().saturating_sub(config.num_tokens);
            generated[from..].to_vec()
        };

        if editor_state.is_open() {
            repaint.request_repaint();
        }
    }
}

/// Note-offs need the same voice ID as their note-on. The decoder emits them in
/// pairs, so tracking a single monotonic counter is enough; overlapping notes
/// from repaired output still use distinct IDs.
fn previous_voice(_pitch: u8, voice: &Cell<i32>) -> i32 {
    voice.get().wrapping_sub(1)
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

/// Map a stream tick to a sample offset from `start` using the host's BBT
/// position. `None` means the event belongs to an earlier part of the current
/// bar and should be dropped rather than fired in a burst.
fn sync_sample(
    start: u64,
    sample_rate: f32,
    tempo: f64,
    pos_beats: f64,
    anchor_beats: f64,
    tick: u64,
) -> Option<u64> {
    let target_beats = anchor_beats + tick as f64 / TICKS_PER_QUARTER;
    let delta_beats = target_beats - pos_beats;
    if delta_beats < -1.0 / TICKS_PER_QUARTER {
        return None;
    }
    let delta_samples = delta_beats / tempo.max(1.0) * 60.0 * f64::from(sample_rate);
    Some((start as f64 + delta_samples).round() as u64)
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
                            RichText::new("embedded transformer · live generator")
                                .size(10.0)
                                .color(MUTED),
                        );
                    });
                });
                ui.add_space(8.0);

                ui.label(RichText::new("CLOCK").size(10.0).strong().color(ACCENT));
                ui.add_space(4.0);
                toggle_card(
                    ui,
                    &setter,
                    &self.params.transport_sync,
                    "Transport Sync",
                    "follow DAW tempo, BBT position and play state",
                    MAGENTA,
                );

                ui.add_space(12.0);
                ui.label(RichText::new("ROUTING").size(10.0).strong().color(ACCENT));
                ui.add_space(4.0);
                toggle_card(
                    ui,
                    &setter,
                    &self.params.midi_trigger,
                    "MIDI Trigger",
                    "host NoteOn seeds the next prompt",
                    ACCENT,
                );
                ui.add_space(5.0);
                toggle_card(
                    ui,
                    &setter,
                    &self.params.midi_thru,
                    "MIDI Thru",
                    "monitor incoming notes to the output",
                    MAGENTA,
                );
                ui.add_space(5.0);
                toggle_card(
                    ui,
                    &setter,
                    &self.params.self_feedback,
                    "Self Feedback",
                    "generated tokens seed the next chunk",
                    ACCENT,
                );
                ui.add_space(8.0);
                param_row(
                    ui,
                    &setter,
                    &self.params.input_channel,
                    "Input Channel",
                    "trigger/thru listen on MIDI channel 1–16",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.output_channel,
                    "Output Channel",
                    "generated and thru notes use MIDI channel 1–16",
                );

                ui.add_space(12.0);
                ui.label(RichText::new("ENGINE").size(10.0).strong().color(ACCENT));
                let tempo_hint = if self.params.transport_sync.value() {
                    "host tempo when available; 96 ticks per quarter"
                } else {
                    "free-running tempo; 96 ticks per quarter"
                };
                param_row(ui, &setter, &self.params.tempo, "Tempo", tempo_hint);
                param_row(
                    ui,
                    &setter,
                    &self.params.temperature,
                    "Temperature",
                    "femtoGPT CDF cutoff",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.velocity,
                    "Velocity",
                    "velocity of generated notes",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.chunk_size,
                    "Chunk Size",
                    "tokens generated per inference call",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.lookahead,
                    "Lookahead",
                    "scheduling buffer ahead of playback",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.velocity_gate,
                    "Velocity Gate",
                    "ignore host notes below this velocity",
                );
                param_row(
                    ui,
                    &setter,
                    &self.params.seed,
                    "Seed",
                    "regenerates the RNG when changed",
                );

                ui.add_space(12.0);
                let stream = self.shared.active_stream.load(Ordering::Relaxed);
                let notes = self.shared.notes_out.load(Ordering::Relaxed);
                let triggers = self.shared.triggers.load(Ordering::Relaxed);
                let pitch = self.shared.trigger_pitch.load(Ordering::Relaxed);
                let last = if pitch == NO_TRIGGER {
                    "—".to_string()
                } else {
                    format!("N{pitch}")
                };
                let clock = if self.shared.sync_active.load(Ordering::Relaxed) {
                    let state = if self.shared.playing.load(Ordering::Relaxed) {
                        "play"
                    } else {
                        "stop"
                    };
                    format!("host {:.0} BPM · {state}", load_f64(&self.shared.tempo))
                } else {
                    "free running".to_string()
                };
                egui::Frame::new()
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (dot, _) =
                                ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.0, ACCENT);
                            ui.label(RichText::new("sp-midi engine").size(11.0).color(TEXT));
                        });
                        ui.label(
                            RichText::new(format!("{clock} · stream {stream}"))
                                .size(10.0)
                                .color(MUTED),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{notes} notes out · {triggers} triggers · last {last}"
                            ))
                            .size(10.0)
                            .color(MUTED),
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
    active_voices: [Option<i32>; 128],
    thru_active: [bool; 128],
    last_input_channel: u8,
    last_output_channel: Channel,
    transport_was_playing: bool,
    transport_was_sync: bool,
    transport_last_beats: Option<f64>,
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
            active_voices: [None; 128],
            thru_active: [false; 128],
            last_input_channel: 0,
            last_output_channel: Channel::Number(0),
            transport_was_playing: false,
            transport_was_sync: false,
            transport_last_beats: None,
            editor_state: EguiEditorState::from_size(MIN_WINDOW_SIZE, INITIAL_ZOOM_FACTOR),
            repaint_notifier: RepaintNotifier::new(),
        }
    }
}

impl Plugin for SpMidiVst3 {
    const NAME: &'static str = "sp-midi Generator";
    const VENDOR: &'static str = "sp-midi";
    const URL: &'static str = "https://example.com/sp-midi";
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
        self.active_voices = [None; 128];
        self.thru_active = [false; 128];
        self.last_input_channel = channel_number(self.params.input_channel.value());
        self.last_output_channel =
            Channel::Number(channel_number(self.params.output_channel.value()));
        self.transport_was_playing = false;
        self.transport_was_sync = false;
        self.transport_last_beats = None;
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
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.shared.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let midi_trigger = self.params.midi_trigger.value();
        let midi_thru = self.params.midi_thru.value();
        let input_channel = channel_number(self.params.input_channel.value());
        let output_channel = Channel::Number(channel_number(self.params.output_channel.value()));
        let gate = self.params.velocity_gate.value();

        // Retrieving or changing a channel must not leave notes ringing on the
        // previous channel, so release them before applying the new routing.
        if output_channel != self.last_output_channel {
            cancel_voices(
                context,
                0,
                &mut self.active_voices,
                self.last_output_channel,
            );
            cancel_thru_voices(context, self.last_output_channel, &mut self.thru_active);
            self.last_output_channel = output_channel;
        }
        if input_channel != self.last_input_channel {
            cancel_thru_voices(context, output_channel, &mut self.thru_active);
            self.last_input_channel = input_channel;
        }

        // Publish the transport once per buffer. Standalone mode is treated as
        // free-running so the embedded model still plays without a DAW.
        let (playing, tempo, beats, bar_start, pos_samples, sync_active) = {
            let transport = context.transport();
            let beats = transport.pos_beats();
            let sync_active = self.params.transport_sync.value()
                && context.plugin_api() != PluginApi::Standalone
                && transport.tempo.is_some()
                && beats.is_some();
            (
                transport.playing,
                transport.tempo,
                beats,
                transport.bar_start_pos_beats(),
                transport.pos_samples(),
                sync_active,
            )
        };
        self.shared.sync_active.store(sync_active, Ordering::SeqCst);
        self.shared.playing.store(playing, Ordering::SeqCst);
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
        if sync_active
            && transport_restarted(
                self.transport_was_sync,
                self.transport_was_playing,
                playing,
                self.transport_last_beats,
                beats,
            )
        {
            self.shared
                .transport_revision
                .fetch_add(1, Ordering::SeqCst);
        }
        self.transport_was_sync = sync_active;
        self.transport_was_playing = playing;
        self.transport_last_beats = if sync_active && playing { beats } else { None };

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

        if sync_active && !playing {
            cancel_voices(context, 0, &mut self.active_voices, output_channel);
            return ProcessStatus::KeepAlive;
        }

        let samples = buffer.samples();
        if samples == 0 {
            return ProcessStatus::Normal;
        }
        let start = if sync_active {
            let host_start = self.shared.pos_samples.load(Ordering::Acquire).max(0) as u64;
            self.playhead = host_start + samples as u64;
            host_start
        } else {
            let start = self.playhead;
            self.playhead += samples as u64;
            start
        };
        self.shared.playhead.store(self.playhead, Ordering::Release);

        let active_stream = self.shared.active_stream.load(Ordering::Acquire);
        if !sync_active && self.shared.origin.load(Ordering::Acquire) < 0 {
            return ProcessStatus::KeepAlive;
        }
        let origin = self.shared.origin.load(Ordering::Acquire).max(0) as u64;
        let rate = samples_per_tick(self.sample_rate, self.params.tempo.value());
        let end = start + samples as u64;

        while let Some(event) = self.shared.ring.peek() {
            if event.stream_id != active_stream {
                // Events from before a retrigger/EOS; discard them.
                self.shared.ring.pop();
                continue;
            }
            let sample = if sync_active {
                let Some(sample) = sync_sample(
                    start,
                    self.sample_rate,
                    load_f64(&self.shared.tempo),
                    load_f64(&self.shared.pos_beats),
                    load_f64(&self.shared.anchor_beats),
                    event.tick,
                ) else {
                    // The event belongs to an earlier part of the current bar.
                    self.shared.ring.pop();
                    continue;
                };
                sample
            } else {
                origin
                    .saturating_add((event.tick as f64 * rate).round().min(u64::MAX as f64) as u64)
            };
            if sample > end {
                // The ring is ordered by tick, so nothing else is due yet.
                break;
            }
            let timing = sample.saturating_sub(start).min((samples - 1) as u64) as u32;

            if event.stream_id != self.active_stream {
                cancel_voices(context, timing, &mut self.active_voices, output_channel);
                self.active_stream = event.stream_id;
            }

            match event.kind {
                RingEventKind::NoteOn {
                    key,
                    velocity,
                    voice,
                } => {
                    let _ = context.try_send_event(NoteEvent::NoteOn {
                        timing,
                        voice_id: VoiceID::ID(voice),
                        channel: output_channel,
                        key: Key::Number(key),
                        velocity,
                    });
                    self.active_voices[usize::from(key)] = Some(voice);
                }
                RingEventKind::NoteOff { key, voice } => {
                    let _ = context.try_send_event(NoteEvent::NoteOff {
                        timing,
                        voice_id: VoiceID::ID(voice),
                        channel: output_channel,
                        key: Key::Number(key),
                        velocity: 0.0,
                    });
                    if self.active_voices[usize::from(key)] == Some(voice) {
                        self.active_voices[usize::from(key)] = None;
                    }
                }
                RingEventKind::Restart => {
                    cancel_voices(context, timing, &mut self.active_voices, output_channel);
                }
            }
            self.shared.ring.pop();
        }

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

    #[test]
    fn ring_preserves_order_and_reports_full() {
        let ring = Ring::new();
        for tick in 0..RING_CAPACITY {
            assert!(ring.push(RingEvent {
                stream_id: 1,
                tick: tick as u64,
                kind: RingEventKind::Restart,
            }));
        }
        assert_eq!(ring.len(), RING_CAPACITY as u64);
        assert!(!ring.push(RingEvent {
            stream_id: 1,
            tick: 999,
            kind: RingEventKind::Restart,
        }));
        for tick in 0..RING_CAPACITY {
            assert_eq!(ring.pop().unwrap().tick, tick as u64);
        }
        assert!(ring.peek().is_none());
    }

    #[test]
    fn velocity_selects_a_middle_duration_bucket() {
        assert_eq!(duration_index_from_velocity(0), 1);
        assert_eq!(duration_index_from_velocity(64), 6);
        assert_eq!(duration_index_from_velocity(127), 11);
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
    fn bbt_scheduling_follows_host_tempo_and_drops_stale_events() {
        // 96 ticks = one quarter note, 24000 samples at 120 BPM / 48 kHz.
        assert_eq!(sync_sample(0, 48_000.0, 120.0, 0.0, 0.0, 96), Some(24_000));
        assert_eq!(sync_sample(0, 48_000.0, 120.0, 1.0, 0.0, 192), Some(24_000));
        assert_eq!(sync_sample(0, 48_000.0, 120.0, 1.0, 0.0, 0), None);
        assert_eq!(sync_sample(0, 48_000.0, 60.0, 0.0, 0.0, 96), Some(48_000));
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
    fn embedded_checkpoint_generates_tokens() {
        let (mut model, config) = model_from_bytes(CHECKPOINT, CONFIG).expect("embedded model");
        let mut rng = StdRng::seed_from_u64(config.seed);
        let tokens = model
            .infer(&mut rng, &[BOS_ID], 8, 0.95, |_| {})
            .expect("generation");
        assert_eq!(tokens.len(), 9);
    }
}
