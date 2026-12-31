# Generative runtime: self-contained VST3 and RTP-MIDI server

**Status:** self-contained VST3/CLAP plugin implemented and smoke-tested on
2026-11-29; the RTP-MIDI server/VST3 client described below remains a future
investigation.

## Motivation

The generation benchmarks in [generative.md](generative.md) showed the first small
femtoGPT model producing ~66 tokens/s at ~15 ms/token with ~19 MB RSS, i.e. 2-7× faster
than playback. Throughput wasn't the blocker; the remaining gap between
a checkpoint and a playable instrument was a real-time transport and a host
integration. The first implementation takes the simpler path: a self-contained
plugin with an embedded checkpoint, so there is no network or session setup.
The server design below is kept for the multi-client/shared-control case.

## Implemented: self-contained VST3/CLAP plugin

`plugin/sp-midi-vst3` is a nice-plug plugin that embeds six
trained models from `plugin/sp-midi-vst3/assets/` with `include_bytes!` and generates
MIDI notes continuously. Part (Drums, Melodic or Piano) and Model (Transformer or
LSTM) pick one, see [model.md](model.md). `scripts/install-models.sh` copies newly
trained ones in. `model.bin` in the same directory is an old femtoGPT checkpoint that
only the library's tests still load.

* `src/nn/embedded.rs` in the main crate loads a model from bytes and runs it in
  plain Rust, without candle. `src/play.rs` supplies the sampler and the streaming
  decoder for the model's token format.
* The model is built and owned entirely on a background thread. Only a lock-free
  SPSC ring and atomics cross the thread boundary, so `process()` never
  allocates. The generator is pull-based: each block publishes the tick it will
  need (including lookahead), and the worker generates only up to that target
  instead of pacing individual events against a wall clock.
* `Transport Sync` is on by default. In VST3/CLAP hosts the plugin follows the
  DAW's tempo, play state and BBT position: streams are anchored once to an
  absolute sample corresponding to the current bar start, generation pauses when
  the transport stops, and a start/loop/locate restarts the stream. Using an
  absolute sample timeline means timing does not depend on the host updating BBT
  inside a single offline process call. Events later than the block end wait for
  a later block; events behind the block start are clamped to its first sample,
  as in bassgen and melevolve. Standalone mode, or a host without usable BBT
  data, falls back to the free-running `Tempo` parameter.
* Offline rendering needs no switch. A synced host is treated as rendering for
  one block when process calls arrive much faster than the audio they represent,
  the buffer is unusually large, or a stopped transport's `pos_samples` advances.
  A playing transport with frozen/stepping host clocks is also detected, because
  REAPER renders this way even when it reports `playing`. The state is recomputed
  every block and never latched, so normal playback cannot inherit it. Render
  detection does not restart the stream: the generator keeps its current tick
  timeline into the render. The block's process call asks the worker for the
  ticks through the end of the buffer and drains the ring on every wait
  iteration. Previously the worker could block on a full ring while `process()`
  waited for progress; the pull-based handoff removes that deadlock. Rendering
  restarts the sample timeline at frame 0 while remembering the stream tick where
  that timeline began, instead of relying on host BBT/`pos_samples`, which REAPER
  can leave frozen. This prevents every note from being stamped at frame 0 with
  zero duration. Rendering therefore runs at roughly generation speed instead of
  10×, but no note is dropped merely because the host rendered faster than
  inference. Free-running mode needs no render detection because there is no host
  BBT to go stale.
* Routing switches: `MIDI Trigger` (on) uses an incoming NoteOn as the first
  `N V D` prompt triple at the next chunk boundary (velocity quantized to a v2
  bin; duration bucket derived from incoming velocity). It does not invalidate
  queued notes or change the stream ID, so dense input cannot make the audio
  thread discard every generated event. `MIDI Thru` (off) monitors incoming notes
  to the output with separate voice IDs; `Self Feedback` (on) feeds each
  generated chunk back as the next prompt. `<EOS>` always restarts from `<BOS>`.
  `Follow Input` (off) uses the last `Follow Bars` bars played in as the prompt
  instead, see [style.md](style.md).
  `Keep State` (on) gives each voice its own copy of the model and carries its
  state from one chunk to the next when the prompt is just the replay of that
  voice's last tokens, instead of starting from zero and replaying the context
  (`nn::embedded::Carry`). See [model-core.md](model-core.md).
  `Input Channel` (default 1) filters trigger/thru notes; `Output Channel`
  (default 1) routes generated and thru notes. Host notes with a wildcard channel
  are accepted.
* `Voice Stack` (default 2, range 1-4) runs that many independent model streams
  inside one plugin instance. They share one tick timeline but have separate
  decoders, prompts, polyphony tables and voice IDs, so they layer instead of
  duplicating each other. Stacked voices are sent on consecutive MIDI channels
  from `Output Channel`, wrapping at 16; only stack voice 0 is seeded by an
  incoming NoteOn. Changing the stack size releases notes from the previous
  layout and restarts all voices. Inference work scales linearly with the stack
  size (1× to 4×).
* Engine controls: tempo (40-240 BPM, free-running only), softmax `Temperature`
  (0.1-1.5 T, default 0.9), `Top K` (0-`VOCAB_SIZE`, default 40; 0 = off), `Top P`
  (0-1, default 0.92; 1 = off), `Repetition Penalty` (1-1.5, default 1.08),
  generated-note velocity (0-1), `Density` (-1 to 1, default 0), chunk size
  (16-128 tokens), lookahead (0.05-1 s), incoming velocity gate (0-127)
  and RNG seed (0-9999). The plugin samples from the
  model's raw logits (`src/runtime.rs`): PAD and grammar-invalid
  tokens are masked, repetition penalty is applied before temperature, then
  the sorted candidates are filtered by top-k and nucleus mass. The CLI uses
  the same sampler. `Density = 0` plays the model's own density. Higher values
  cap note and rest lengths while sampling, from half a bar at 0.25 down to a
  16th at 1, so the model itself plays more often, and values below 0 make it play
  less (see [density.md](density.md)). It adds no model calls. The earlier pentatonic
  gap filler is gone.
* Chunks are decoded, converted to the shared tick timeline, sorted by
  `(tick, voice)` and pushed to the ring only as needed to satisfy the audio
  block's target tick. Note-on and note-off events carry distinct voice IDs and
  sample-accurate `timing` values; late events are clamped into the block instead
  of discarded.
* The dark egui editor uses two columns: CLOCK and ROUTING on the left, ENGINE
  on the right. A status strip pinned above the controls shows live
  clock/play state, queued-vs-sent/refused-note, trigger, voice-count and stream
  counters. Counters are cumulative for the plugin instance so a completed
  render's figures survive activation cycles. The clock reads `render` only for
  a stopped synced transport that looks like a render.

Build and test:

```sh
scripts/build-plugin.sh                 # release .so and standalone binary
INSTALL=1 scripts/build-plugin.sh       # also copy into ~/.vst3
cargo test --release --manifest-path plugin/sp-midi-vst3/Cargo.toml
plugin/sp-midi-vst3/target/release/sp-midi-vst3 --backend dummy
```

The release `.so` is about 30 MB on Linux, of which the six models are 18 MB.

**Validation so far:** plugin tests cover the SPSC ring, channel mapping/wildcard
input, voice-stack channel wrapping, density pass-through/gap filling, BBT
scheduling, transport start/loop/locate detection, sampler grammar masks,
top-k/repetition behaviour, and embedded checkpoint generation. The standalone
binary ran with the dummy backend. Earlier v1 JACK runs validated standalone
scheduling and MIDI output; those runs are not DAW transport tests and predate
the v2 vocabulary/velocity change. No DAW was available for host-compatibility
or real BBT-sync testing.

**Checkpoint choice:** [model-core.md](model-core.md) has the measurements behind the
drum and melodic models and [piano.md](piano.md) those behind the piano ones.

**No installation was needed on this machine:** Rust 1.100.1 satisfies
nice-plug's MSRV (1.88), JACK and ALSA libraries are present, and the local
nice-plug checkout builds. A DAW is optional; `jack_midi_dump` was used for
verification. The plugin builds against the patched nice-plug in `vendor/nice-plug`.

## Proposed future architecture: RTP-MIDI server + client

```text
sp-midi serve (Rust, background thread)
  checkpoint + RNG  ──> infer_with_sampler(per-token callback)
        token pairs ──> streaming decoder ──> scheduled note-on/off
                                      │
                                      └──> RTP-MIDI sender (UDP)
                                                   │
                                     network (LAN / localhost)
                                                   │
VST3 client (plugin in DAW)
  network thread ──> timestamped event queue ──> process(): NoteEvent<timing>
                                                   │
                                                   └──> host's MIDI output / synth
```

A separate, plain TCP/WebSocket control channel should carry non-MIDI commands
(start/stop, checkpoint selection, sampler settings, seed, lookahead).
RFC 6295 defines a MIDI payload format, not a general RPC channel.

## Protocol notes to verify

* [RFC 6295](https://www.rfc-editor.org/info/rfc6295) ("RTP Payload Format for
  MIDI") maps the 16 MIDI channels plus system messages onto an RTP stream. A
  payload starts with a variable-length MIDI command section (delta-time +
  command list), optionally followed by a recovery journal. UDP streams
  default to journalling; TCP streams do not.
* The RFC deliberately leaves session management to SDP/SIP/RTSP; the
  `a=rtpmap:96 rtp-midi/<clock-rate>` line carries the clock rate, which is
  *not* in each packet. Session setup is the main interoperability question.
* In practice, Apple's MIDI Network Driver ("AppleMIDI") is the common
  implementation: two consecutive UDP ports (control N, MIDI N+1), mDNS
  advertisement as `_apple-midi._udp`, `IN`/`OK`/`NO`/`BY` invitation packets,
  `CK` clock-sync exchanges (100 µs timestamp units, resync at least every
  60 s), and `RS` journal feedback on the control port. Packets may carry
  future timestamps that a receiver must defer. Wireshark has an AppleMIDI
  dissector, which will help debugging.
* Rust options: the `rtpmidi` crate (0.4.4, tokio-based; invitation, mDNS and
  SysEx, **no recovery journal**) is a useful reference or prototype
  dependency, but it is GPL-3.0-or-later, which conflicts with this project's
  MIT license if distributed. Alternatives: implement the minimal sender
  (RTP header + command section + AppleMIDI handshake) in-tree, or keep the
  server non-distributed/local-only during evaluation and revisit licensing.

## VST3 client notes to verify

* **nice-plug 0.4.2 is checked out at `~/github/nice-plug`**
  (<https://codeberg.org/RustAudio/nice-plug>). It is the community-recommended
  successor to NIH-plug and the natural Rust path: VST3/CLAP export via
  `nice_export_vst3!`, note events carry `timing`/`channel`/`note`/`velocity`/
  `voice_id`, and `MIDI_OUTPUT` forwards notes into the host. Licensing is much
  cleaner than old NIH-plug: the framework is ISC and its `vst3` 0.3.0 bindings
  are MIT/Apache-2.0 (no GPLv3 `vst3-sys`). MSRV is 1.88, below the installed
  Rust 1.100.1. The project still describes itself as experimental, so host
  compatibility needs testing.
* **JUCE 9.0.5 is also checked out at `~/github/JUCE`**, as the mature C++
  alternative with broad host support and MIDI/audio callback classes that fit
  the timestamped-event queue design. Its licensing (GPL vs commercial) still
  needs a decision for the intended distribution.
* Plugin audio callback constraints apply: no allocation, no blocking network
  I/O in `process()`. A background thread must receive RTP packets, convert
  timestamps to sample offsets relative to the host's current time, and hand
  events to the audio thread through a lock-free ring buffer (or the framework's
  event queue).

## Latency and streaming constraints

* Token latency depends on model size/hardware; v2 note events are `N V D`
  triples (3 tokens) and rests are `R D` pairs (2 tokens). A scheduling lookahead
  should absorb jitter and network reordering; RFC 6295 recommends 0-200 ms of
  media time per RTP packet.
* Our events are normalized at 96 ticks/quarter. The sender must emit a note-on
  and a scheduled note-off, handle overlapping notes/polyphony, and preserve
  generated velocity. `repair_tokens` is batch-oriented today; a streaming
  grammar-aware decoder is needed so incomplete tails are not dropped while
  generating.
* `EmbeddedModel::infer_with_sampler` has a per-token callback and gives the sampler
  raw logits, so streaming and sampling need no model changes. Most of the models
  were trained on 64 to 128 tokens, so they have little long-term structure. The
  drum and piano transformers were trained on 256.

## Model-engine performance options

These notes are about femtoGPT, when the plugin ran it at about 15 ms a token. The
plugin has since moved to the LSTM and a transformer with a key-value cache, both in
plain Rust: [model-core.md](model-core.md) has their timings.

The engine was already fast enough on that CPU (i7-3770, 8 cores, AVX
but no AVX2/FMA), but there were several levers if lower latency or a smaller
client was needed:

| Technique | Expected gain | Cost / risk |
| --- | --- | --- |
| Build with `-C target-cpu=native`, `lto`, `codegen-units=1` | Maybe 10-30%, no code change | Must be benchmarked on an idle machine; see caveat below |
| Parallelise matmul (rayon over rows, or BLAS) | Potentially 2-4× lower token latency | Requires patching/forking femtoGPT: `Tensor` matmul is a serial loop today, while training parallelises by cloning graphs |
| KV cache / incremental attention | Removes per-token recompute of the full 64-token forward | Needs graph-level changes; modest at context 64, more valuable if context grows |
| Smaller retrained model (e.g. embedding 32, 2 layers, context 32) | ~2-4× faster inference | Quality regression; requires another training run |
| Quantization **at rest** (int8 or f16 weights, dequantize on load) | Inference-only checkpoint from 2.6 MB to well under 1 MB; faster load/network transfer | Easy in our own crate; **no compute speedup** because the engine stays f32 |
| True int8/f16 compute | Large on newer hardware | Upstream fork required: `TensorElement` is only `f32`/`usize`, `GeneralTensor` only `Float`/`Usize`, and functions return `Tensor<f32>`. This CPU has no AVX2/FMA, so dequantisation overhead may erase the gain |
| femtoGPT's OpenCL `gpu` feature | Large if a GPU is available | No OpenCL device was detected here |
| Parallel generation of several streams (graph clones) | Higher throughput, same per-stream latency | Useful for a server with many clients, not for single-note latency |

A `-C target-cpu=native` build compiles cleanly. Timing comparisons were
inconclusive because the 50k training run was saturating all cores: the idle
baseline was ~15 s per 1,000 tokens, while loaded runs ranged 31-45 s
(baseline) and 26-48 s (native). Re-run A/B on a quiet machine before adopting
any build flag.

## Is a self-contained VST3 viable?

Yes, and it's what the plugin is now. These were the estimates made beforehand, with
femtoGPT. Size-wise it looked comfortable:

* The minimal `nice-plug` VST3 example (`midi_inverter`) builds to a **1.3 MB**
  release `cdylib` on this machine.
* The `sp-midi` CLI binary was **2.4 MB** including femtoGPT, `midly`,
  the tokenizer, and the CLI framework; a plugin can reuse most of that code.
* Model weights were 218,259 × 4 bytes ≈ **0.83 MB**. The 2.6 MB training
  checkpoint includes AdamW moments/velocity; an inference-only checkpoint
  (strip `OptimizerState`) would be ~0.85 MB and could be embedded with
  `include_bytes!`.

That pre-GUI estimate suggested **2-4 MB**; the egui editor brought the
release bundle to ~11 MB, and the six models to about 30 MB, still below
typical commercial VST3 bundles (tens to hundreds of MB). Size is not the reason
to prefer a server.

The real viability questions were runtime ones: generating at ~15 ms/token on a
background thread uses a sizable fraction of one core if run flat out, so the
plugin should pace generation to the note rate and keep the audio callback
lock-free; `(note, duration)` pairs need a streaming decoder; and every plugin
instance would carry its own model and thread. A server wins on shared state,
multi-client control, and central checkpoint switching; a self-contained plugin
wins on simplicity (no RTP sessions, no network jitter) for a single instrument.
Musical quality remains the limiting factor either way.

## Staged investigation plan

1. Write a standalone RTP-MIDI sender that emits a fixed generated sequence;
   verify packet structure with Wireshark and playback with an existing
   AppleMIDI receiver. Decide in-tree implementation vs `rtpmidi` dependency.
2. Build a minimal VST3 receiver with the local nice-plug checkout (JUCE 9.0.5
   as fallback) that logs or forwards incoming notes; test host compatibility
   and sample-accurate timing in a DAW. The self-contained plugin above already
   covers the local note-generation case, so this step only matters for the
   shared-server design.
3. Add the control channel and a continuous generation loop with a bounded
   lookahead; measure end-to-end latency, dropped/late events, and CPU load.
4. Port the plugin's grammar-masked sampler to the server design, then consider
   longer context or different losses as a separate track.

## Open questions

* Is AppleMIDI session setup sufficient, or is SDP/SIP interoperability needed?
* Which DAWs/hosts do we care about, and do they expose MIDI *output* from a
  plugin while it is generating (some hosts only route note input)?
* How should clock drift between server and DAW audio clock be corrected?
* Do we need multiple clients and shared session state, or one local client?
* Nice-plug (Rust, ISC) or JUCE (C++, GPL/commercial) for the VST3 client?
* License-compatible RTP implementation, or keep the runtime local-only?
