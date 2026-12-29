# sp-midi for agents

sp-midi builds Stochastic Parrot, a VST3 and CLAP plugin that generates drum,
melodic or piano MIDI parts from small neural networks trained on the Lakh MIDI
Dataset and, for piano, MAESTRO. The piano models are CC BY-NC-SA 4.0.
This file is the entry point for tools that read plugin descriptions. For
working on the code, read `AGENTS.md` instead.

## The profile

[`plugin/sp-midi-vst3/profile.ttl`](plugin/sp-midi-vst3/profile.ttl) describes
the plugin in Turtle, in the `trn:` vocabulary
(`http://purl.org/stuff/transmissions/`) that the
[downspout](https://github.com/danja/downspout) plugins and
[plugin-universe](https://plugin-universe.com) use. It is also served at
<https://danja.github.io/sp-midi/profile.ttl>, and both pages there link to it
with `<link rel="alternate" type="text/turtle">`.

| Plugin | Role | Profile |
|--------|------|---------|
| [Stochastic Parrot](https://github.com/danja/sp-midi) | MIDI generator: drum, melodic or piano parts from an embedded transformer or LSTM, synced to the host transport or free-running, seeded by incoming notes | [profile.ttl](plugin/sp-midi-vst3/profile.ttl) |

In short:

- Role `trn:MidiGenerator`. It produces `trn:Midi`, `trn:DrumMidi` and
  `trn:MelodyMidi`, and accepts `trn:Midi` (host notes seed the next phrase).
- Formats `trn:VST3` and `trn:CLAP`, bundle `sp-midi.vst3`, vendor `danja`.
- It doesn't need the host transport (it free-runs without one), and it
  doesn't read Conductor CCs.
- It goes before a drum instrument such as downspout's DrumKit, or a synth when
  Part is Melodic or Piano. Its audio output is silent.
- All 21 parameters are listed with their symbols, ranges and defaults. The
  symbols are the plugin's parameter ids, and a test in
  `plugin/sp-midi-vst3/src/lib.rs` keeps the two lists the same.

[web/about.html](https://danja.github.io/sp-midi/about.html) explains the
tokens, the models and each control in prose.
