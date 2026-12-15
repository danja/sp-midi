//! A tiny VST3 host that does to the plugin what Reaper does when routing
//! changes: widen the buses, deactivate and activate, jump the position, and
//! send blocks in bursts. Loads the built module, so it checks the real thing.
//!
//! cargo run --release --example vst3_host -- MODULE.so SCENARIO
//!
//! Scenarios: steady, burst, wide, narrow, null, reactivate, race, midi, render.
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
const BLOCK: usize = 512;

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
    unsafe fn addEvent(&self, _e: *mut Event) -> tresult {
        self.received.fetch_add(1, Ordering::Relaxed);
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

struct Host {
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
        println!(
            "ok: {} events out, slowest call {:?}",
            host.notes, host.slowest
        );
        host.deactivate();
        host.component.terminate();
    }
}
