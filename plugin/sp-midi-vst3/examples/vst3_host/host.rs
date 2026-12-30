//! A tiny VST3 host that does to the plugin what Reaper does when routing
//! changes: widen the buses, deactivate and activate, jump the position, and
//! send blocks in bursts. Loads the built module, so it checks the real thing.
//!
//! cargo run --release --example vst3_host -- MODULE.so SCENARIO
//!
//! Scenarios: steady, burst, wide, narrow, null, reactivate, race, midi, render,
//! follow, groove (the follow input with Follow Input off).
//! Exits 0 when it survives, 2 when a process call takes over 5 seconds.

use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use vst3::Steinberg::Vst::*;
use vst3::Steinberg::*;
use vst3::{Class, ComPtr, ComWrapper, Interface};

extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RATE: f64 = 48_000.0;
/// Note-ons out, by pitch.
static PITCHES: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];
const BLOCK: usize = 512;
/// Host position of the block being processed, and the note-ons so far as
/// (position, channel).
static POSITION: AtomicU64 = AtomicU64::new(0);
static ONSETS: std::sync::Mutex<Vec<(u64, i16)>> = std::sync::Mutex::new(Vec::new());

/// A fixed list of input notes, or a counter of output notes.
struct Events {
    input: Vec<Event>,
    received: AtomicU64,
}
impl Class for Events {
    type Interfaces = (IEventList,);
}
impl IEventListTrait for Events {
    unsafe fn getEventCount(&self) -> int32 {
        self.input.len() as int32
    }
    unsafe fn getEvent(&self, index: int32, e: *mut Event) -> tresult {
        *e = self.input[index as usize];
        kResultOk
    }
    unsafe fn addEvent(&self, e: *mut Event) -> tresult {
        self.received.fetch_add(1, Ordering::Relaxed);
        if (*e).r#type == Event_::EventTypes_::kNoteOnEvent as u16 {
            let pitch = (*e).__field0.noteOn.pitch.clamp(0, 127) as usize;
            PITCHES[pitch].fetch_add(1, Ordering::Relaxed);
            let at = POSITION.load(Ordering::Relaxed) + (*e).sampleOffset as u64;
            ONSETS
                .lock()
                .unwrap()
                .push((at, (*e).__field0.noteOn.channel));
        }
        kResultOk
    }
}

fn events(input: Vec<Event>) -> (ComWrapper<Events>, ComPtr<IEventList>) {
    let wrapper = ComWrapper::new(Events {
        input,
        received: AtomicU64::new(0),
    });
    let pointer = wrapper.to_com_ptr::<IEventList>().unwrap();
    (wrapper, pointer)
}

/// One parameter's new value, at the start of a block.
struct Queue {
    id: ParamID,
    value: f64,
}
impl Class for Queue {
    type Interfaces = (IParamValueQueue,);
}
impl IParamValueQueueTrait for Queue {
    unsafe fn getParameterId(&self) -> ParamID {
        self.id
    }
    unsafe fn getPointCount(&self) -> int32 {
        1
    }
    unsafe fn getPoint(
        &self,
        _index: int32,
        offset: *mut int32,
        value: *mut ParamValue,
    ) -> tresult {
        *offset = 0;
        *value = self.value;
        kResultOk
    }
    unsafe fn addPoint(&self, _offset: int32, _value: ParamValue, _index: *mut int32) -> tresult {
        kResultFalse
    }
}

/// Parameter changes for one process call.
struct Changes {
    queues: Vec<ComPtr<IParamValueQueue>>,
}
impl Class for Changes {
    type Interfaces = (IParameterChanges,);
}
impl IParameterChangesTrait for Changes {
    unsafe fn getParameterCount(&self) -> int32 {
        self.queues.len() as int32
    }
    unsafe fn getParameterData(&self, index: int32) -> *mut IParamValueQueue {
        self.queues[index as usize].as_ptr()
    }
    unsafe fn addParameterData(
        &self,
        _id: *const ParamID,
        _index: *mut int32,
    ) -> *mut IParamValueQueue {
        null_mut()
    }
}

struct Host {
    /// Parameter changes to send with the next block.
    params: Vec<(ParamID, f64)>,
    component: ComPtr<IComponent>,
    processor: ComPtr<IAudioProcessor>,
    started: Instant,
    /// Milliseconds since start at which the current process call began, or 0.
    in_call: Arc<AtomicU64>,
    position: i64,
    notes: u64,
    slowest: Duration,
}
unsafe impl Send for Host {}
unsafe impl Sync for Host {}

impl Host {
    unsafe fn load(path: &str) -> Self {
        let path = CString::new(path).unwrap();
        let module = dlopen(path.as_ptr(), 2);
        assert!(!module.is_null(), "could not load the module");
        let entry = dlsym(module, c"ModuleEntry".as_ptr());
        if !entry.is_null() {
            let entry: extern "system" fn(*mut c_void) -> bool = std::mem::transmute(entry);
            entry(module);
        }
        let get = dlsym(module, c"GetPluginFactory".as_ptr());
        let get: extern "system" fn() -> *mut IPluginFactory = std::mem::transmute(get);
        let factory = ComPtr::from_raw(get()).unwrap();
        let mut info: PFactoryInfo = std::mem::zeroed();
        factory.getFactoryInfo(&mut info);
        let vendor: String = info
            .vendor
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8 as char)
            .collect();
        println!("vendor: {vendor}");
        let mut class: PClassInfo = std::mem::zeroed();
        factory.getClassInfo(0, &mut class);
        let mut object: *mut c_void = null_mut();
        let iid = <IComponent as Interface>::IID;
        factory.createInstance(
            class.cid.as_ptr() as FIDString,
            iid.as_ptr() as FIDString,
            &mut object,
        );
        let component = ComPtr::from_raw(object as *mut IComponent).unwrap();
        component.initialize(null_mut());
        let processor = component.cast::<IAudioProcessor>().unwrap();
        let started = Instant::now();
        let in_call = Arc::new(AtomicU64::new(0));
        let watch = in_call.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(100));
            let since = watch.load(Ordering::SeqCst);
            if since > 0 && started.elapsed().as_millis() as u64 > since + 5000 {
                println!("HUNG: a process call took over 5 seconds");
                std::process::exit(2);
            }
        });
        Host {
            component,
            processor,
            started,
            in_call,
            position: 0,
            notes: 0,
            params: Vec::new(),
            slowest: Duration::ZERO,
        }
    }

    unsafe fn activate(&self, mode: i32) {
        let mut setup = ProcessSetup {
            processMode: mode,
            symbolicSampleSize: 0,
            maxSamplesPerBlock: BLOCK as i32,
            sampleRate: RATE,
        };
        self.processor.setupProcessing(&mut setup);
        self.component.setActive(1);
        self.processor.setProcessing(1);
    }

    unsafe fn deactivate(&self) {
        self.processor.setProcessing(0);
        self.component.setActive(0);
    }

    /// Set a parameter by its name. Like a host's automation, the change goes
    /// in with the next process call.
    unsafe fn set_param(&mut self, title: &str, normalized: f64) {
        let controller = self.component.cast::<IEditController>().unwrap();
        for index in 0..controller.getParameterCount() {
            let mut info: ParameterInfo = std::mem::zeroed();
            controller.getParameterInfo(index, &mut info);
            let name: String = info
                .title
                .iter()
                .take_while(|c| **c != 0)
                .map(|c| char::from_u32(u32::from(*c as u16)).unwrap_or('?'))
                .collect();
            if name == title {
                self.params.push((info.id, normalized));
                println!("{title} set to {normalized}");
                return;
            }
        }
        panic!("no parameter called {title}");
    }

    /// Ask for a channel count the way a host does when a track widens.
    unsafe fn arrange(&self, channels: u32) {
        let mut input: SpeakerArrangement = (1u64 << channels) - 1;
        let mut output = input;
        let result = self
            .processor
            .setBusArrangements(&mut input, 1, &mut output, 1);
        println!(
            "{channels} channels: {}",
            if result == kResultOk {
                "accepted"
            } else {
                "refused"
            }
        );
    }

    unsafe fn block(&mut self, ins: usize, outs: usize, null: bool, notes: Vec<Event>) {
        let mut input = vec![vec![0.1f32; BLOCK]; ins];
        let mut output = vec![vec![0.0f32; BLOCK]; outs];
        let mut in_ptrs: Vec<*mut f32> = input.iter_mut().map(|c| c.as_mut_ptr()).collect();
        let mut out_ptrs: Vec<*mut f32> = output.iter_mut().map(|c| c.as_mut_ptr()).collect();
        if null {
            in_ptrs.fill(null_mut());
        }
        let mut in_bus: AudioBusBuffers = std::mem::zeroed();
        in_bus.numChannels = ins as i32;
        in_bus.__field0.channelBuffers32 = in_ptrs.as_mut_ptr();
        let mut out_bus: AudioBusBuffers = std::mem::zeroed();
        out_bus.numChannels = outs as i32;
        out_bus.__field0.channelBuffers32 = out_ptrs.as_mut_ptr();

        let beats = self.position as f64 / RATE * 2.0;
        POSITION.store(self.position as u64, Ordering::Relaxed);
        let mut context: ProcessContext = std::mem::zeroed();
        use ProcessContext_::StatesAndFlags_::*;
        context.state =
            (kPlaying | kTempoValid | kProjectTimeMusicValid | kBarPositionValid) as u32;
        context.sampleRate = RATE;
        context.projectTimeSamples = self.position;
        context.projectTimeMusic = beats;
        context.barPositionMusic = (beats / 4.0).floor() * 4.0;
        context.tempo = 120.0;

        let (_input_events, in_events) = events(notes);
        let (output_events, out_events) = events(Vec::new());
        let mut data: ProcessData = std::mem::zeroed();
        data.numSamples = BLOCK as i32;
        data.numInputs = 1;
        data.numOutputs = 1;
        data.inputs = &mut in_bus;
        data.outputs = &mut out_bus;
        data.inputEvents = in_events.as_ptr();
        data.outputEvents = out_events.as_ptr();
        data.processContext = &mut context;
        let changes = ComWrapper::new(Changes {
            queues: self
                .params
                .drain(..)
                .map(|(id, value)| {
                    ComWrapper::new(Queue { id, value })
                        .to_com_ptr::<IParamValueQueue>()
                        .unwrap()
                })
                .collect(),
        });
        let changes = changes.to_com_ptr::<IParameterChanges>().unwrap();
        data.inputParameterChanges = changes.as_ptr();
        let start = Instant::now();
        self.in_call.store(
            self.started.elapsed().as_millis() as u64 + 1,
            Ordering::SeqCst,
        );
        self.processor.process(&mut data);
        self.in_call.store(0, Ordering::SeqCst);
        self.slowest = self.slowest.max(start.elapsed());
        self.notes += output_events.received.load(Ordering::Relaxed);
        self.position += BLOCK as i64;
    }
}

fn note_off(pitch: i16, offset: i32) -> Event {
    let mut event: Event = unsafe { std::mem::zeroed() };
    event.r#type = Event_::EventTypes_::kNoteOffEvent as u16;
    event.sampleOffset = offset;
    event.__field0.noteOff = NoteOffEvent {
        channel: 0,
        pitch,
        velocity: 0.0,
        noteId: -1,
        tuning: 0.0,
    };
    event
}

fn note(pitch: i16) -> Event {
    let mut event: Event = unsafe { std::mem::zeroed() };
    event.r#type = Event_::EventTypes_::kNoteOnEvent as u16;
    event.__field0.noteOn = NoteOnEvent {
        channel: 0,
        pitch,
        tuning: 0.0,
        velocity: 0.8,
        length: 0,
        noteId: -1,
    };
    event
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scenario = args[2].as_str();
    let block_time = Duration::from_secs_f64(BLOCK as f64 / RATE);
    unsafe {
        let mut host = Host::load(&args[1]);
        host.arrange(2);
        host.activate(0);
        match scenario {
            "steady" => {
                for _ in 0..400 {
                    host.block(2, 2, false, vec![]);
                    std::thread::sleep(block_time);
                }
            }
            // Blocks computed ahead in bursts, with the position jumping.
            "burst" => {
                for jump in 0..60i64 {
                    host.position = (jump * 37 % 50) * 96_000;
                    for _ in 0..20 {
                        host.block(2, 2, false, vec![]);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            "wide" | "narrow" | "null" => {
                let (ins, outs) = match scenario {
                    "wide" => (4, 4),
                    "narrow" => (2, 1),
                    _ => (2, 2),
                };
                for _ in 0..20 {
                    host.block(2, 2, false, vec![]);
                    std::thread::sleep(block_time);
                }
                host.deactivate();
                host.arrange(outs as u32);
                host.activate(0);
                for _ in 0..100 {
                    host.block(ins, outs, scenario == "null", vec![]);
                    std::thread::sleep(block_time);
                }
            }
            "reactivate" => {
                for cycle in 0..100 {
                    if cycle % 3 != 0 {
                        host.deactivate();
                    }
                    host.activate(0);
                    for _ in 0..5 {
                        host.block(2, 2, false, vec![]);
                    }
                }
            }
            // Bus changes on one thread while another is in process.
            "race" => {
                let component = host.component.clone();
                let processor = host.processor.clone();
                struct Shared(ComPtr<IComponent>, ComPtr<IAudioProcessor>);
                unsafe impl Send for Shared {}
                let shared = Shared(component, processor);
                let done = Arc::new(AtomicBool::new(false));
                let finished = done.clone();
                let thread = std::thread::spawn(move || {
                    let shared = shared;
                    while !finished.load(Ordering::SeqCst) {
                        shared.1.setProcessing(0);
                        shared.0.setActive(0);
                        shared.0.setActive(1);
                        shared.1.setProcessing(1);
                        std::thread::sleep(Duration::from_millis(15));
                    }
                });
                for _ in 0..1500 {
                    host.block(2, 2, false, vec![]);
                    std::thread::sleep(Duration::from_millis(2));
                }
                done.store(true, Ordering::SeqCst);
                thread.join().unwrap();
            }
            "midi" => {
                for i in 0..400 {
                    host.block(
                        2,
                        2,
                        false,
                        (0..(i % 40)).map(|k| note(30 + k as i16)).collect(),
                    );
                    std::thread::sleep(Duration::from_millis(3));
                }
            }
            // Follow Input on, with a drum groove played in: kick and rimshot
            // on alternate beats, ride on eighths. At 120 BPM an eighth is
            // 12,000 samples.
            "follow" | "groove" => {
                host.set_param("Follow Input", if scenario == "follow" { 1.0 } else { 0.0 });
                for _ in 0..800 {
                    let start = host.position;
                    let mut played = Vec::new();
                    for offset in 0..BLOCK as i64 {
                        let sample = start + offset;
                        if sample % 12_000 != 0 {
                            continue;
                        }
                        let eighth = sample / 12_000;
                        let mut pitches = vec![51];
                        match eighth % 4 {
                            0 => pitches.push(36),
                            2 => pitches.push(37),
                            _ => {}
                        }
                        for pitch in pitches {
                            let mut on = note(pitch);
                            on.sampleOffset = offset as i32;
                            played.push(on);
                            played
                                .push(note_off(pitch, (offset as i32 + 200).min(BLOCK as i32 - 1)));
                        }
                    }
                    host.block(2, 2, false, played);
                    std::thread::sleep(block_time);
                }
            }
            // Keep State on: each voice carries its model state, in real
            // time and then in a render. KEEP_OFF=1 runs it with Keep State
            // off and SEED=N sets the seed, to compare note counts.
            "keep" => {
                host.set_param("Keep State", if std::env::var("KEEP_OFF").is_ok() { 0.0 } else { 1.0 });
                if let Ok(seed) = std::env::var("SEED") {
                    host.set_param("Seed", seed.parse::<f64>().unwrap() / 9999.0);
                }
                for _ in 0..400 {
                    host.block(2, 2, false, vec![]);
                    std::thread::sleep(block_time);
                }
                host.deactivate();
                host.activate(2);
                for _ in 0..800 {
                    host.block(2, 2, false, vec![]);
                }
                assert!(host.notes > 0, "no notes with Keep State on");
            }
            // Part on Piano with one voice, in real time and then in a render.
            // LSTM=1 plays the LSTM instead of the transformer.
            "piano" => {
                host.set_param("Part", 1.0);
                host.set_param("Voice Stack", 0.0);
                if std::env::var("LSTM").is_ok() {
                    host.set_param("Model", 1.0);
                }
                for _ in 0..400 {
                    host.block(2, 2, false, vec![]);
                    std::thread::sleep(block_time);
                }
                host.deactivate();
                host.activate(2);
                for _ in 0..800 {
                    host.block(2, 2, false, vec![]);
                }
                assert!(host.notes > 0, "no notes from the piano part");
            }
            // Accompany, with a two-bar melody that the host loops over by moving
            // its position back. LIVE=1 plays along, LSTM=1 plays the
            // LSTM instead of the transformer.
            "accompany" => {
                let live = std::env::var("LIVE").is_ok();
                host.set_param("Accompany", if live { 0.5 } else { 1.0 });
                host.set_param("Loop Bars", 1.0 / 15.0);
                if std::env::var("LSTM").is_ok() {
                    host.set_param("Model", 1.0);
                }
                let line = [72, 76, 79, 76, 74, 77, 81, 77];
                let loop_blocks = 192_000 / BLOCK as i64;
                for pass in 0..4 {
                    ONSETS.lock().unwrap().clear();
                    host.position = 0;
                    for _ in 0..loop_blocks {
                        let mut played = Vec::new();
                        for offset in 0..BLOCK as i64 {
                            let sample = host.position + offset;
                            let pitch = line[(sample / 24_000) as usize % 8];
                            let mut event = match sample % 24_000 {
                                0 => note(pitch),
                                20_000 => note_off(pitch, 0),
                                _ => continue,
                            };
                            event.sampleOffset = offset as i32;
                            played.push(event);
                        }
                        host.block(2, 2, false, played);
                        std::thread::sleep(block_time);
                    }
                    let onsets = ONSETS.lock().unwrap();
                    let mut line = format!("pass {pass}:");
                    for channel in 0..3 {
                        let on = || onsets.iter().filter(|onset| onset.1 == channel);
                        let first = on().map(|onset| onset.0).min();
                        let ms = first.map_or(0.0, |at| at as f64 / RATE * 1000.0);
                        line += &format!(" ch{} {} (first {ms:.0} ms)", channel + 1, on().count());
                    }
                    println!("{line}");
                }
                assert!(host.notes > 0, "no accompaniment");
            }
            // A render the host announces, as fast as it will go.
            "render" => {
                host.deactivate();
                host.activate(2);
                for _ in 0..1500 {
                    host.block(2, 2, false, vec![]);
                }
            }
            other => panic!("unknown scenario {other}"),
        }
        let mut pitches: Vec<(u64, usize)> = PITCHES
            .iter()
            .enumerate()
            .map(|(pitch, count)| (count.load(Ordering::Relaxed), pitch))
            .filter(|(count, _)| *count > 0)
            .collect();
        pitches.sort_by(|a, b| b.cmp(a));
        let top: Vec<String> = pitches
            .iter()
            .take(6)
            .map(|(count, pitch)| format!("{pitch}x{count}"))
            .collect();
        println!("pitches out: {}", top.join(" "));
        println!(
            "ok: {} events out, slowest call {:?}",
            host.notes, host.slowest
        );
        host.deactivate();
        host.component.terminate();
    }
}
