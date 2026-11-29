//! Self-contained sp-midi instrument: an embedded checkpoint generates notes on
//! a background thread and the audio callback emits them sample-accurately.
//!
//! The model is built *inside* the worker thread because femtoGPT's `CpuGraph`
//! contains non-`Send` function objects. Only the lock-free event ring and a few
//! atomics cross the thread boundary, so `process()` never allocates or blocks.

use nice_plug::midi::{Channel, Key, VoiceID};
use nice_plug::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use sp_midi::runtime::{model_from_bytes, MusicEventKind, StreamingDecoder};
use sp_midi::tokens::{BOS_ID, EOS_ID};
use std::cell::UnsafeCell;
use std::cell::{Cell, RefCell};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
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
const LOOKAHEAD_SECONDS: f64 = 0.35;
const CHUNK_TOKENS: usize = 64;
const RING_CAPACITY: usize = 4096;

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
    /// Stream ID currently expected by the audio callback.
    active_stream: AtomicU32,
    stop: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        let shared = Self {
            ring: Ring::new(),
            playhead: AtomicU64::new(0),
            origin: AtomicI64::new(-1),
            control: AtomicU64::new(0),
            active_stream: AtomicU32::new(0),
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
        self.active_stream.store(0, Ordering::SeqCst);
        self.stop.store(false, Ordering::SeqCst);
    }
}

#[derive(Params)]
struct PluginParams {
    #[id = "tempo"]
    tempo: FloatParam,
    #[id = "temperature"]
    temperature: FloatParam,
}

impl Default for PluginParams {
    fn default() -> Self {
        Self {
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
        }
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
}

impl Default for SpMidiVst3 {
    fn default() -> Self {
        Self {
            params: Arc::new(PluginParams::default()),
            shared: Arc::new(Shared::new()),
            worker: None,
            sample_rate: 48_000.0,
            playhead: 0,
            active_stream: 0,
            active_voices: [None; 128],
        }
    }
}

fn samples_per_tick(sample_rate: f32, bpm: f32) -> f64 {
    f64::from(sample_rate) * 60.0 / (f64::from(bpm.max(1.0)) * TICKS_PER_QUARTER)
}

fn lookahead_samples(sample_rate: f32) -> u64 {
    (LOOKAHEAD_SECONDS * f64::from(sample_rate)).round() as u64
}

fn cancel_voices(
    context: &mut impl ProcessContext<SpMidiVst3>,
    timing: u32,
    voices: &mut [Option<i32>; 128],
) {
    for (key, voice) in voices.iter_mut().enumerate() {
        if let Some(id) = *voice {
            let _ = context.try_send_event(NoteEvent::NoteOff {
                timing,
                voice_id: VoiceID::ID(id),
                channel: Channel::Number(0),
                key: Key::Number(key as u8),
                velocity: 0.0,
            });
            *voice = None;
        }
    }
}

fn generation_worker(shared: Arc<Shared>, params: Arc<PluginParams>, sample_rate: f32) {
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
    let mut rng = StdRng::seed_from_u64(config.seed);
    let decoder = RefCell::new(StreamingDecoder::new());
    let mut prompt = vec![BOS_ID];
    let mut stream_id = 1u32;
    let mut next_voice = 1i32;
    let mut last_control = shared.control.load(Ordering::SeqCst);

    shared.active_stream.store(stream_id, Ordering::SeqCst);
    shared.origin.store(
        (shared.playhead.load(Ordering::SeqCst) + lookahead_samples(sample_rate)) as i64,
        Ordering::SeqCst,
    );

    while !shared.stop.load(Ordering::SeqCst) {
        let control = shared.control.load(Ordering::SeqCst);
        if control != last_control {
            last_control = control;
            decoder.replace(StreamingDecoder::new());
            prompt = vec![BOS_ID];
            stream_id = stream_id.wrapping_add(1);
            next_voice = next_voice.wrapping_add(1);
            shared.active_stream.store(stream_id, Ordering::SeqCst);
            shared.origin.store(
                (shared.playhead.load(Ordering::SeqCst) + lookahead_samples(sample_rate)) as i64,
                Ordering::SeqCst,
            );
        }

        // `infer` replays the prompt through its callback; those tokens belong
        // to the previous chunk and must not be decoded a second time.
        let skip = Cell::new(prompt.len());
        let sid = Cell::new(stream_id);
        let voice = Cell::new(next_voice);
        let saw_eos = Cell::new(false);
        let pending: RefCell<Vec<PendingEvent>> = RefCell::new(Vec::new());
        let temperature = params.temperature.value().clamp(0.0, 1.0);
        let bpm = params.tempo.value();

        let generated = match model.infer(&mut rng, &prompt, CHUNK_TOKENS, temperature, |token| {
            if skip.get() > 0 {
                skip.set(skip.get() - 1);
                return;
            }

            let mut events = Vec::new();
            decoder.borrow_mut().push(token, &mut events);
            let current_sid = sid.get();
            for event in events {
                let kind = match event.kind {
                    MusicEventKind::NoteOn { pitch, velocity } => {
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

        // Overlapping notes can produce a note-off after a later note-on.
        // Sorting by `(stream, tick)` before queueing keeps the ring ordered,
        // which lets the audio callback stop at the first event that is not
        // yet due.
        let mut pending = pending.into_inner();
        pending.sort_by_key(|event| (event.stream_id, event.tick));
        let mut queued_stream = None;
        for event in pending {
            if queued_stream != Some(event.stream_id) {
                queued_stream = Some(event.stream_id);
                shared
                    .active_stream
                    .store(event.stream_id, Ordering::SeqCst);
                shared.origin.store(
                    (shared.playhead.load(Ordering::SeqCst) + lookahead_samples(sample_rate))
                        as i64,
                    Ordering::SeqCst,
                );
            }

            // Pace generation to playback: never queue notes further than the
            // lookahead ahead of the audio thread.
            loop {
                if shared.stop.load(Ordering::SeqCst) {
                    return;
                }
                let origin = shared.origin.load(Ordering::SeqCst);
                if origin >= 0 {
                    let playhead = shared.playhead.load(Ordering::SeqCst);
                    let due = (origin as u64).saturating_add(
                        (event.tick as f64 * samples_per_tick(sample_rate, bpm)).round() as u64,
                    );
                    if due.saturating_sub(playhead) <= lookahead_samples(sample_rate) {
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(2));
            }

            let ring_event = RingEvent {
                stream_id: event.stream_id,
                tick: event.tick,
                kind: event.kind,
            };
            while !shared.ring.push(ring_event) {
                if shared.stop.load(Ordering::SeqCst) {
                    return;
                }
                thread::sleep(Duration::from_millis(2));
            }
        }

        stream_id = sid.get();
        next_voice = voice.get();
        prompt = if saw_eos.get() {
            vec![BOS_ID]
        } else {
            let from = generated.len().saturating_sub(config.num_tokens);
            generated[from..].to_vec()
        };
    }
}

/// Note-offs need the same voice ID as their note-on. The decoder emits them in
/// pairs, so tracking a single monotonic counter is enough; overlapping notes
/// from repaired output still use distinct IDs.
fn previous_voice(_pitch: u8, voice: &Cell<i32>) -> i32 {
    voice.get().wrapping_sub(1)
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

    type Editor = ();
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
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
        self.shared.reset();
        let shared = self.shared.clone();
        let params = self.params.clone();
        let sample_rate = buffer_config.sample_rate;
        self.worker = Some(
            match thread::Builder::new()
                .name("sp-midi-generator".to_string())
                .spawn(move || generation_worker(shared, params, sample_rate))
            {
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
        while let Some(event) = context.next_event() {
            if matches!(event, NoteEvent::NoteOn { .. }) {
                // Retrigger: the worker sees the counter change, starts a new
                // stream, and publishes a fresh stream ID.
                self.shared.control.fetch_add(1, Ordering::SeqCst);
                self.shared.origin.store(-1, Ordering::SeqCst);
            }
        }

        let samples = buffer.samples();
        if samples == 0 {
            return ProcessStatus::Normal;
        }
        let start = self.playhead;
        self.playhead += samples as u64;
        self.shared.playhead.store(self.playhead, Ordering::Release);

        let origin = self.shared.origin.load(Ordering::Acquire);
        let active_stream = self.shared.active_stream.load(Ordering::Acquire);
        if origin < 0 {
            return ProcessStatus::KeepAlive;
        }
        let origin = origin as u64;
        let rate = samples_per_tick(self.sample_rate, self.params.tempo.value());
        let end = start + samples as u64;

        while let Some(event) = self.shared.ring.peek() {
            if event.stream_id != active_stream {
                // Events from before a retrigger/EOS; discard them.
                self.shared.ring.pop();
                continue;
            }
            let sample = origin
                .saturating_add((event.tick as f64 * rate).round().min(u64::MAX as f64) as u64);
            if sample > end {
                // The ring is ordered by tick, so nothing else is due yet.
                break;
            }
            let timing = sample.saturating_sub(start).min((samples - 1) as u64) as u32;

            if event.stream_id != self.active_stream {
                cancel_voices(context, timing, &mut self.active_voices);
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
                        channel: Channel::Number(0),
                        key: Key::Number(key),
                        velocity,
                    });
                    self.active_voices[usize::from(key)] = Some(voice);
                }
                RingEventKind::NoteOff { key, voice } => {
                    let _ = context.try_send_event(NoteEvent::NoteOff {
                        timing,
                        voice_id: VoiceID::ID(voice),
                        channel: Channel::Number(0),
                        key: Key::Number(key),
                        velocity: 0.0,
                    });
                    if self.active_voices[usize::from(key)] == Some(voice) {
                        self.active_voices[usize::from(key)] = None;
                    }
                }
                RingEventKind::Restart => {
                    cancel_voices(context, timing, &mut self.active_voices);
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
    fn embedded_checkpoint_generates_tokens() {
        let (mut model, config) = model_from_bytes(CHECKPOINT, CONFIG).expect("embedded model");
        let mut rng = StdRng::seed_from_u64(config.seed);
        let tokens = model
            .infer(&mut rng, &[BOS_ID], 8, 0.95, |_| {})
            .expect("generation");
        assert_eq!(tokens.len(), 9);
    }
}
