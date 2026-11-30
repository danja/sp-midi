# Model

## Purpose

Wrap the local [femtoGPT](https://github.com/keyvank/femtoGPT) implementation
(at `~/github/femtoGPT`) in an API suited to this project: a stream of tokens
in during training and a stream of tokens out during generation. Keep the
upstream code as untouched as possible.

## femtoGPT baseline

femtoGPT v0.2.0 is a pure-Rust minimal GPT with CPU and OpenCL GPU backends
(selected at compile time with the `gpu` feature). Relevant API surface:

* `GPT::new(rng, graph, batch_size, vocab_size, embedding_degree, num_tokens,
  num_layers, num_heads, head_size, dropout)` — `batch_size` is `None` for CPU
  training (batches are parallelised across graph clones) and `Some(n)` for GPU.
* `train_cpu(...)` / `train(...)` — take a `&[usize]` dataset, batch count,
  optimizer, learning-rate closure, and a callback.
* `infer(rng, prompt: &[usize], count, temperature, callback)` — emits token
  IDs through a callback and returns the full sequence.
* `TrainingState` is `serde`/`bincode` serializable;
  `get_training_state` / `set_training_state` handle checkpoints, including
  optional optimizer state.

Upstream's own hyperparameters are a useful smoke-test baseline: context 64,
embedding degree 64, 4 layers, 4 heads, head size 16 (`num_heads * head_size`
must equal `embedding_degree`), batch 32, dropout 0, AdamW optimizer.

## Decisions

* Start with femtoGPT as a path dependency at `~/github/femtoGPT`, but vendor a
  small fork once live sampling needed raw logits. The fork lives at
  `vendor/femto-gpt` and adds only `GPT::infer_with_sampler`; everything else
  stays upstream-compatible.
* Add `midly` 0.5.3 for MIDI parsing/writing, with its `strict` feature enabled
  so malformed LMD files are detected (see [data-prep.md](data-prep.md)).
* The project's own crate owns the vocabulary config, dataset manifest, and
  checkpoint metadata; femtoGPT owns only weights and the computation graph.
* A checkpoint is a bundle: serialized `TrainingState` plus the hyperparameters
  and tokenizer/vocabulary version needed to reconstruct the same `GPT`.
* `VOCAB_VERSION` is bumped when the token grammar/vocabulary changes. V2 uses
  166 symbols with `N V D` note triples and `R D` rest pairs; v1 checkpoints and
  token streams are incompatible and must be regenerated/retrained.
* Initial hyperparameters follow upstream for the first end-to-end test.
  Increase context length only after profiling: attention cost grows
  quadratically with `num_tokens`. Musical phrases plausibly need more than 64
  tokens; 128 or 256 are the first candidates to benchmark.
* Prerequisite: a Rust toolchain. Installed at `~/.cargo/bin`; non-login shells
  in this environment need `export PATH="$HOME/.cargo/bin:$PATH"`.
* femtoGPT is now vendored at `vendor/femto-gpt`. A fresh clone therefore builds
  without a sibling checkout. The only patch is the additive
  `infer_with_sampler` API; `infer` still delegates to the legacy sampler.
* `src/model.rs` implements `MidiTokenizer` against femtoGPT's `Tokenizer`
  trait, `ModelConfig` with version checks, checkpoint save/load
  (`TrainingState` via `bincode` + JSON sidecar), and the AdamW LR schedule.

## Wrapper API

The wrapper should expose two narrow interfaces:

1. **Training input** — consume an iterator of canonical token strings from
   [data-prep.md](data-prep.md), encode them with the fixed vocabulary from
   [tokenizer.md](tokenizer.md), and produce one flat `Vec<usize>` per shard,
   which is what femtoGPT expects.
2. **Generation output** — load a checkpoint, seed a prompt, call `infer`, and
   forward each emitted token to a decoder/stream consumer as it arrives.

Both interfaces must be usable from a small CLI first, so that a later VST
wrapper can call the same library API.

## Constraints and gotchas

* femtoGPT takes the whole training dataset as one `&[usize]` slice and samples
  random windows from it; a full Lakh corpus will not fit in memory as `usize`
  values. `sp-midi` now shards by token file: `--shard-index`/`--shard-count`
  select streams by their position in the sorted file list, so each process
  only materialises `1/count` of the corpus. The optimizer step lives in the
  checkpoint's `TrainingState`, so resuming on the next shard preserves the
  global AdamW state and LR schedule without patching femtoGPT. Windows do not
  cross shard boundaries; with shards of tens of millions of tokens the loss
  of boundary windows is negligible.
* Model shape (vocab size, embedding degree, context, heads, head size) is
  effectively frozen once weights are saved; upstream only supports reusing
  weights across different layer counts. Version the config and refuse to load
  a mismatched checkpoint.
* Positional encodings are fixed at `num_tokens`; changing context length
  invalidates a checkpoint.
* `sync()` must be called before reading parameter tensors from the graph.

## Current implementation

`ModelConfig` records config/vocabulary versions, vocabulary size, embedding
degree, context length, layers, heads/head size, dropout, and seed. A checkpoint
is `model.bin` (bincode `TrainingState`, including optimizer state) plus
`model.json` (the config). Loading refuses a mismatched config. The training
harness also retains numbered `checkpoint-step-<step>.bin`/`.json` copies so a
held-out evaluation can pick the best one and copy it to `best.bin`/`best.json`.

Training uses `CpuGraph` with `batch_size: None`, as upstream recommends for
CPU. CLI generation and in-training samples use the vendored fork's
`infer_with_sampler` with grammar-aware top-k/top-p sampling; the live plugin
uses the same sampler in its background worker. No further femtoGPT changes are
needed: long runs call `train_cpu` once per shard/segment, resuming from
`model.bin` each time. `scripts/train-dev.sh` exposes this as
`SHARD_INDEX`/`SHARD_COUNT`.

## Open questions

* CPU vs GPU for the dev runs (GPU requires OpenCL; CPU is simpler and matches
  the upstream default).
* Whether to train from scratch or warm-start from any existing upstream model
  (unlikely to be useful given the different vocabulary).
