# sp-midi

sp-midi is a MIDI generator plugin for VST3 and CLAP hosts. Put it on a
track in front of a drum instrument, press play, and it makes up parts as it
goes, in time with the DAW. The notes come from a small neural network
running on the CPU. You choose the model from a menu, and you can push it
toward busier or sparser playing. The name is short for Stochastic Parrot for
MIDI: it plays the kind of thing it heard in training, with variation, and
nothing more clever than that.

It's a research project, mostly about drums at the moment. There are no
prebuilt binaries yet. It's developed on Linux and tested in Reaper.

![sp-midi architecture: training with the CLI, the live plugin, and the two plugin models](docs/architecture.svg)

## Building and installing

The plugin is built with [nice-plug](https://codeberg.org/RustAudio/nice-plug),
which has to be checked out at `~/github/nice-plug` (change the paths in
`plugin/sp-midi-vst3/Cargo.toml` if yours is elsewhere). Rust 1.100.1 is
recent enough. The standalone app needs the JACK and ALSA development
libraries.

```sh
git clone https://github.com/danja/sp-midi.git
cd sp-midi
INSTALL=1 scripts/build-plugin.sh       # builds and installs to ~/.vst3
```

Without `INSTALL=1` it only builds. The standalone app runs without a DAW:

```sh
plugin/sp-midi-vst3/target/release/sp-midi-vst3 --backend dummy
```

## Using it

In Reaper, add sp-midi to a track's FX chain and put a drum instrument after
it. sp-midi sends MIDI on Output Channel 1 by default; set it to 10 if your
kit expects General MIDI drums there. With Transport Sync on (the default) it
plays when the DAW plays and follows its tempo and bar position. It also works
when rendering offline.

The Model menu picks the network. LSTM was trained on drum parts from the
Lakh MIDI Dataset and plays at about the density of real drum parts. It's
also cheap to run. Transformer is the femtoGPT model the plugin started with
and is sparser. Switching restarts the parts.

For drums, Temperature around 0.8 and Repetition Penalty 1.0 work best. The
penalty's default of 1.08 discourages the repetition a groove needs.

| Control | Default | What it does |
|---|---|---|
| Model | Transformer | Transformer or LSTM |
| Transport Sync | on | follow the DAW's tempo, play state and bar position |
| Tempo | 120 BPM | used when not synced |
| MIDI Trigger | on | an incoming note seeds the next phrase |
| MIDI Thru | off | pass incoming notes to the output |
| Self Feedback | on | each phrase carries on from the last one |
| Input Channel | 1 | channel for triggers and thru |
| Output Channel | 1 | channel for generated notes |
| Voice Stack | 2 | 1-4 independent parts on consecutive channels |
| Temperature | 0.9 | higher plays less predictably |
| Top K, Top P | 40, 0.92 | limit sampling to the likeliest choices |
| Repetition Penalty | 1.08 | above 1 discourages repeating; use 1.0 for drums |
| Velocity | 0.8 | velocity of generated notes |
| Density | 0 | 0 is the model's own density; higher plays more often |
| Chunk Size | 64 | tokens generated per step |
| Lookahead | 0.35 s | how far ahead of playback notes are generated |
| Velocity Gate | 1 | ignore incoming notes softer than this |
| Seed | 42 | change it for a different performance |

## How it works

Music is turned into tokens: a note is three of them (pitch, velocity and
duration), a rest is two, and one more marks notes that start together.
There are 167 different tokens. A model is trained to predict the next token
from the ones before, and playing is just sampling from it one token at a
time.

In the plugin that happens on a background thread. The sampler only allows
tokens that make sense after the last one, and Density works here by capping
note and rest lengths, so the model plays more often but still picks every
drum itself. The decoded notes go into a lock-free queue, and the audio
thread takes them out and sends them at the exact sample they're due. It
never waits on the model. The worker generates only as far ahead as the
audio thread asks for, which is what keeps offline renders in step.

The two models differ in how they remember. The transformer looks back over
the last 64 tokens for each new one, about 10 ms a token. The LSTM carries a
small state from token to token, about 0.09 ms. On the same data and at the
same size the LSTM also came out ahead, with lower held-out loss and density
closer to real drum parts (`docs/model-core.md`).

## Training your own models

The `sp-midi` command-line tool does the rest: preparing data, training,
evaluation and generation. It needs the
[Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get) in
`data/lmd_full`, or the 405-file sample in `data-preserve/sample-midi.zip`.

```sh
cargo build --release
DATA_DIR=data/drums20k COUNT=20000 bash scripts/prepare-drums.sh

target/release/sp-midi train --core lstm --hidden 112 --layers 2 \
  --tokens-dir data/drums20k/train-tokens --checkpoint data/drums20k/lstm/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000

target/release/sp-midi generate --checkpoint data/drums20k/lstm/model.safetensors \
  --count 1500 --temperature 0.8 --repetition-penalty 1.0 --channel 10 \
  --output data/drums20k/lstm/listen.tok
```

`generate` writes a `.mid` next to the `.tok`. `--core` is `femto`, `candle`
(a faster transformer, CLI only) or `lstm`. `sp-midi evaluate` gives held-out
loss and `sp-midi metrics` measures generated music against the training
data. `scripts/compare-codecs.sh` runs both for several checkpoints. To use
an LSTM in the plugin, copy its `model.safetensors` and `model.json` to
`plugin/sp-midi-vst3/assets/lstm.safetensors` and `lstm.json`, and rebuild.

## More

The design notes and experiment write-ups are indexed in
[docs/index.md](docs/index.md): token formats in `docs/codecs.md`, model
cores in `docs/model-core.md`, density in `docs/density.md`, and the plugin
runtime in `docs/runtime.md`. The plan with its progress log is
[improve-plan.md](improve-plan.md), and [commands.md](commands.md) lists what
to run next. AI assistants should start with [AGENTS.md](AGENTS.md). Docs
follow [docs/danify.md](docs/danify.md).

MIT licensed.
