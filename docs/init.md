# Stochastic Parrot for MIDI

This is the plan the project started from, kept as it was. The plugin exists now, and
its models are transformers and LSTMs of our own rather than femtoGPT:
[model.md](model.md) describes them and [runtime.md](runtime.md) the plugin.

This is the project initialization information. A lot is to be decided, but the first step will be to create guiding documentation in the files listed in [index.md](index.md). These should be considered living documents, expected to be revised many times as the project progresses.

[sp-midi](https://github.com/danja/sp-midi) will be a toolkit for exploring the use of a tiny transformer model. A hypothetical goal is to create a generative model that is small and performative enough to be wrapped in a VST plugin and used live at runtime. This is of doubtful feasibility, but useful to view as an objective.

The training will be done with data from the [Lakh Midi Dataset](https://colinraffel.com/projects/lmd/#get), specifically LMD-full - The full collection of 176,581 deduped MIDI files. Each file is named according to its MD5 checksum. Please note - no attempt was made to remove invalid MIDI files from this collection; as a result it contains a few thousand files which are likely corrupt.

The midi files will have track data extracted into arrays that will ultimately be represented as a string of tokens formed from a construction like `((note, duration)(silence, duration))+`. There is a *lot* of data so the preparation code needs to be fast - it will be implemented in Rust. It will also be necessary to use a small subset of the data during system development - say 1,000 midi files. The plan for this should go in [data-prep.md](data-prep.md)

The transformer model will be based on [femtoGPT](https://github.com/keyvank/femtoGPT). It began as a local checkout at `~/github/femtoGPT` and is now vendored in this repository at `vendor/femto-gpt` (with only an additive `infer_with_sampler` patch).

In the first instance femtoGPT will be wrapped in an API such that a stream of data may be fed into it during training and generative phases, with an output stream available in the latter phase. 