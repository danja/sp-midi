# sp-midi

sp-midi is a MIDI generator plugin for VST3 and CLAP hosts. Put it on a
track in front of a drum instrument, press play, and it makes up parts as it
goes, in time with the DAW. The notes come from a small neural network
running on the CPU. You choose the model from a menu, and you can push it
toward busier or sparser playing. The name is short for Stochastic Parrot for
MIDI: it plays the kind of thing it heard in training, with variation, and
nothing more clever than that.

It's a research project, mostly about drums at the moment. It's developed on
Linux and tested in Reaper. The Windows and macOS builds come from CI and haven't
been tried in a DAW yet. There's also a browser version, the same
models compiled to WebAssembly, at https://danja.github.io/sp-midi/.

![sp-midi architecture: training with the CLI, the live plugin, and the plugin's models](docs/architecture.svg)

## Getting the plugin

Every push builds Linux, Windows and macOS versions on GitHub Actions. Open
the latest run of the Plugin workflow under the repository's Actions tab and
download `sp-midi-linux-x86_64`, `sp-midi-windows-x86_64` or
`sp-midi-macos-universal`. Tagged versions also go on the Releases page. Each
zip holds `sp-midi.vst3`, `sp-midi.clap` and a standalone app. Copy the VST3
to `~/.vst3` (Linux), `C:\Program Files\Common Files\VST3` (Windows) or
`~/Library/Audio/Plug-Ins/VST3` (macOS), or the CLAP to the matching `CLAP`
folder. The macOS build is signed ad hoc, not notarized, so macOS may block
it until you run `xattr -dr com.apple.quarantine` on the bundle.

To build it yourself you need Rust, and on Linux the ALSA, JACK and X11
development packages (the list is in `.github/workflows/plugin.yml`).
nice-plug comes from crates.io.

```sh
git clone https://github.com/danja/sp-midi.git
cd sp-midi
scripts/bundle-plugin.sh                # bundles in plugin/sp-midi-vst3/target/bundled
INSTALL=1 scripts/build-plugin.sh       # Linux: build and install the VST3 to ~/.vst3
```

The standalone app runs without a DAW:
`plugin/sp-midi-vst3/target/release/sp-midi-vst3 --backend dummy`.

## Using it

In Reaper, add Stochastic Parrot (vendor danja) to a track's FX chain and put
a drum instrument after it, or a synth if you set Part to Melodic or Piano. The plugin
sends MIDI on Output Channel 1 by default; set it to 10 if your kit expects
General MIDI drums there. With Transport Sync on (the default) it
plays when the DAW plays and follows its tempo and bar position. It also works
when rendering offline.

Part chooses between drums, melodic parts and piano, and Model between a transformer
and an LSTM, so there are six networks, described in [docs/model.md](docs/model.md).
They are trained on MIDI only, from random weights. The two drum models were trained on all
110,000 drum parts in the Lakh MIDI Dataset, and the melodic ones on parts from
20,000 songs. The transformers have about 1.2 million parameters and the LSTMs
about 210,000, or 570,000 for piano. The drum transformer looks back over 256 tokens, several bars,
so it picks up and keeps the groove it is given; it repeats bars more than real
drum parts do. The drum LSTM varies a little more. The melodic ones were trained on single instruments and can
come up with anything from a bass line to chords. Switching restarts the
parts.

Piano was trained on recordings of classical piano competitions, with their free
timing, chords and pedal. It doesn't follow the DAW's bars, and plays at the
recorded speed at 120 BPM. Set Voice Stack to 1 and Repetition Penalty to 1.0 for
it: at the default 1.08 it drifts out of key ([docs/piano.md](docs/piano.md)). The
piano models aren't for commercial use, see Licence below.

For melodic parts, set Voice Stack to 1. Each voice is made up separately, so
two of them can be in different keys. For drums and a melody together, put the
plugin on two tracks. They share the DAW's tempo and bars but don't listen to
each other.

To add parts to what you play, send your MIDI to the plugin and set Accompany. Live plays
along and follows your chords a little late. Loop is for a phrase that repeats: set Loop
Bars to its length, and the plugin listens once through, then plays to it. Say with
Input Is whether you play the melody, bass or chords. The others come out on their own
channels: bass on Output Channel, chords on the next, melody on the one after. Part and
Voice Stack don't matter here. Model picks the melodic model, and both fit equally well.
The parts are busier than in real songs, so try Density at -0.2 to -0.35
([docs/accompany-rules.md](docs/accompany-rules.md)).

The default Temperature (0.9) and Repetition Penalty (1.08) suit the drum and
melodic models. Both
drum models repeat enough already: at Temperature 0.8 and Repetition Penalty
1.0 they often get stuck on one drum.

| Control | Default | What it does |
|---|---|---|
| Part | Drums | Drums, Melodic or Piano |
| Model | Transformer | Transformer or LSTM |
| Transport Sync | on | follow the DAW's tempo, play state and bar position |
| Tempo | 120 BPM | used when not synced |
| MIDI Trigger | on | an incoming note seeds the next phrase |
| MIDI Thru | off | pass incoming notes to the output |
| Follow Input | off | the last bars played in become the prompt, so the output carries on in their style ([docs/style.md](docs/style.md)) |
| Follow Bars | 2 | 1-4 bars of input in that prompt |
| Self Feedback | on | each phrase carries on from the last one |
| Keep State | on | carry the model's state between chunks instead of replaying the context: less work (a third as much with the drum transformer), and the drum LSTM repeats a little less |
| Input Channel | 1 | channel for triggers and thru |
| Output Channel | 1 | channel for generated notes |
| Voice Stack | 2 | 1-4 independent parts on consecutive channels |
| Temperature | 0.9 | higher plays less predictably |
| Top K, Top P | 40, 0.92 | limit sampling to the likeliest choices |
| Repetition Penalty | 1.08 | above 1 discourages repeating |
| Model Velocity | on | play the velocities the model picks; off sends every note at Velocity |
| Velocity | 1 | scales the model's velocities, or with Model Velocity off, the velocity of every note |
| Density | 0 | 0 is the model's own density; above 0 plays more often, below 0 less often |
| Chunk Size | 64 | tokens generated per step |
| Lookahead | 0.35 s | how far ahead of playback notes are generated |
| Velocity Gate | 1 | ignore incoming notes softer than this |
| Seed | 42 | change it for a different performance |
| Accompany | Off | Live or Loop: play other parts to go with the input |
| Loop Bars | 4 | 1-16, the length of the loop for Loop |
| Input Is | Melody | the part you play: Melody, Bass or Chords |
| Add Bass, Add Chords, Add Melody | on | which parts to add; the one you play is left out |

## How it works

Music is turned into tokens: a note is three of them (pitch, velocity and
duration), a rest is two, and one more marks notes that start together.
There are 167 different tokens. A model is trained to predict the next token
from the ones before, and playing is just sampling from it one token at a
time.

In the plugin that happens on a background thread. The sampler only allows
tokens that make sense after the last one, and Density works here by limiting
note and rest lengths: a longest length above 0, so the model plays more often,
and a shortest one below 0, so it plays less often. It still picks every drum
itself. The decoded notes go into a lock-free queue, and the audio
thread takes them out and sends them at the exact sample they're due. It
never waits on the model. The worker generates only as far ahead as the
audio thread asks for, which is what keeps offline renders in step.

The two kinds of model differ in how they remember. The transformer looks
back over up to 256 tokens (drums and piano) or 64 (melodic) for each new one, and the
LSTM carries a small state from token to token. The LSTMs take about 0.06 ms a
token and the transformers about 0.7 ms on a desktop PC. With Keep State off,
every 64-token chunk first replays the whole context, which for the drum
transformer costs about 190 ms a chunk per voice on that PC, against 55 ms with
it on, the default (`docs/model-core.md`).

## In the browser

`web/` is a page that runs the same six models in WebAssembly, in a worker
thread. It plays drums, a melody, both, or piano on a small built-in kit and synth, can
send them to a MIDI port through Web MIDI, draws the notes as they play, and
saves what it played as a MIDI file. `wasm/` is the wasm-bindgen wrapper around the
library (`Generator`, see `wasm/src/lib.rs`), so the models can be used from
other JavaScript too. The Web workflow builds it on every push and publishes
`main` to GitHub Pages. To run it locally:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130
bash scripts/build-web.sh               # wasm into web/pkg, models into web/models
python3 -m http.server -d web 8000      # then open http://localhost:8000
```

The page fetches each model from `web/models/` when it is first chosen, so it
only downloads what it plays: 0.84 MB for an LSTM (2.3 MB for piano), 4.8 MB for a transformer.
The browser always carries each part's model state between chunks (the
plugin's Keep State).

## Training your own models

The `sp-midi` command-line tool does the rest: preparing data, training,
evaluation and generation. It needs the
[Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get) in
`data/lmd_full`, or the 405-file sample in `data-preserve/sample-midi.zip`.

```sh
cargo build --release
MERGE_TRACKS=1 SPLIT_BY=song DATA_DIR=data/drums20k COUNT=20000 bash scripts/prepare-drums.sh

target/release/sp-midi train --core lstm --hidden 112 --layers 2 \
  --tokens-dir data/drums20k/train-tokens --checkpoint data/drums20k/lstm/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000

target/release/sp-midi generate --checkpoint data/drums20k/lstm/model.safetensors \
  --count 1500 --temperature 0.8 --repetition-penalty 1.0 --channel 10 \
  --output data/drums20k/lstm/listen.tok
```

`generate` writes a `.mid` next to the `.tok`. `--core` is `candle`
(a transformer, the default), `lstm` or `femto` (the first, slower transformer). `sp-midi evaluate` gives held-out
loss and `sp-midi metrics` measures generated music against the training
data. `scripts/compare-codecs.sh` runs both for several checkpoints. To use
a candle or LSTM model in the plugin and the browser version, copy it in with
`scripts/install-models.sh lstm=data/drums20k/lstm` (or `transformer`,
`melodic-lstm`, `melodic-transformer`) and rebuild.

## More

[How it works](https://danja.github.io/sp-midi/about.html) describes the system
and every control in more detail.

The design notes and experiment write-ups are indexed in
[docs/index.md](docs/index.md): token formats in `docs/codecs.md`, model
cores in `docs/model-core.md`, density in `docs/density.md`, and the plugin
runtime in `docs/runtime.md`. Accompany is described in
[docs/accompany.md](docs/accompany.md), and
[docs/accompany-rules.md](docs/accompany-rules.md) explains how it picks its notes. The plan with its progress log is
[improve-plan.md](improve-plan.md), and [commands.md](commands.md) lists what
to run next. AI assistants should start with [AGENTS.md](AGENTS.md). Tools that read plugin descriptions should start with [README.agents.md](README.agents.md), which points to the Turtle profile in `plugin/sp-midi-vst3/profile.ttl`. Docs
follow [docs/danify.md](docs/danify.md).

## Licence

The code is MIT licensed. Model weights follow the licence of the data they were
trained on, so piano models are different: they are trained on the
[MAESTRO dataset](https://g.co/magenta/maestro-dataset) v3.0.0 (Hawthorne et
al., "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO
Dataset", ICLR 2019), which is
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Their
weights are under CC BY-NC-SA 4.0 too: you can share and adapt them with credit,
under the same licence, but not for commercial purposes. This applies to any
checkpoint in this repository with `piano` in its file name, and to those files
inside a plugin or browser build that includes them. They are
`piano-transformer` and `piano-lstm` in
[plugin/sp-midi-vst3/assets](plugin/sp-midi-vst3/assets/PIANO-LICENCE.md). The drum and melodic models were
trained on the Lakh MIDI Dataset, not on MAESTRO.
