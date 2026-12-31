# Training Data Preparation

## Purpose

Turn the [Lakh Midi Dataset](https://colinraffel.com/projects/lmd/#get) (LMD-full)
into the token streams consumed by the [tokenizer](tokenizer.md). This is the
first executable stage of the pipeline and must be fast: there are 176,581
files, named by their MD5 checksum, and no attempt was made upstream to remove
corrupt files.

## Decisions

* Implementation language is **Rust**, for parsing throughput and to share a
  toolchain with the models (see [model.md](model.md)).
* Use [`midly`](https://crates.io/crates/midly) 0.5.3 for MIDI parsing (and
  later writing in [generative.md](generative.md)). It is fast, handles SMF
  edge cases, and offers both a lenient mode and a `strict` feature. Enable
  `strict`: LMD contains corrupt files that the default mode would plow
  through, producing silently damaged data. Strict parsing lets us classify a
  file as bad and log it.
* Two dataset tiers:
  * **full**: every inventoried file (nominally 176,581; 178,561 observed),
    used only once the pipeline is proven.
  * **dev**: ~1,000 files, used for all system development.
* The dev subset is chosen **deterministically**: sort the file paths, shuffle
  with a fixed seed, take the first 1,000, and write the result to a manifest
  (e.g. `data/dev-manifest.txt`). Every later stage reads the manifest, so the
  subset is reproducible.
* Corrupt or unparseable files are **skipped and logged**, never fatal. The
  upstream collection is known to contain a few thousand likely-bad files.
* Keep the original files untouched; all derived data goes under `data/`
  (which should be gitignored).

## Pipeline

1. Inventory: download `lmd_full.tar.gz` (1,768,163,879 bytes; SHA-256
   `6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b`) and
   extract it to `data/lmd_full`, where files are named `<md5>.mid` under a
   directory keyed by the first hex digit. Enumerate source files, record path,
   size, and filename checksum; write a sorted catalogue. Detect duplicates by
   checksum even though the collection is described as deduplicated. The
   on-disk copy has **178,561** uniquely named files, not the 176,581 quoted in
   [init.md](init.md); the generated inventory is the source of truth and the
   discrepancy should be investigated before scaling up.
2. Extraction: read each file into a byte buffer first, then call
   `Smf::parse(&bytes)` (parsed types borrow the buffer). Normalize into track
   arrays of note events (pitch, onset, duration, velocity) on a fixed tick
   grid. Resolve PPQ/tempo differences at this stage so downstream stages see
   one time base. Isolate failures per file.
3. Serialization: convert the arrays to the canonical token-string form
   `((note, duration)(silence, duration))+` described in
   [init.md](init.md) and write one token stream per non-empty track, named
   `<md5>.<track>.tok`.
4. Validation: check that every emitted stream decodes back to a valid
   event sequence; record note/duration histograms, token counts per file,
   empty tracks, and skipped-file reasons.

## Performance and resilience

* Stream files one at a time; do not hold the corpus in memory during
  extraction. Parallelise across files (e.g. `rayon`) with bounded concurrency.
* Make stages **resumable**: skip inputs whose expected output already exists,
  and append failures to an error log rather than restarting a long run.
* Emit periodic progress (files processed, tokens produced, failures) so a
  multi-hour full-corpus run can be monitored.
* Save summary statistics with the manifest; they inform duration buckets and
  context-length choices in [tokenizer.md](tokenizer.md) and
  [model.md](model.md).

## Current implementation

The `sp-midi` binary implements this stage:

```sh
cargo run --release -- inventory         # data/inventory.txt
cargo run --release -- select-dev        # data/dev-manifest.txt (seed 42)
cargo run --release -- extract           # data/dev/tokens, errors.tsv, summary.json
cargo run --release -- validate          # checks every stream decodes
cargo run --release -- split-validation  # data/dev/{train,val}-tokens + split.txt
```

Dev-run results: 1,000 inputs produced 5,039 track streams containing 3,501,769
notes; 44 files were rejected by strict parsing (malformed chunks/events, not
MIDI files, mismatched track counts). 167,714 durations exceeded the largest
bucket and were clamped, which is a signal to revisit the table in
[tokenizer.md](tokenizer.md). All 5,039 streams passed `validate`.

A reproducible 90/10 split (`SHA256(seed:filename)`, seed 42) divides those
streams into 4,529 training and 510 validation files; `data/dev/split.txt`
records every assignment.

By default each stream is assigned on its own, so two tracks of one song can
end up on opposite sides. `split-validation --split-by song` (or
`SPLIT_BY=song` with `prepare-full.sh` and `prepare-drums.sh`) hashes the song
part of the name instead and keeps all its tracks together. This matters for
drums, where Lakh often splits the kit over several tracks. On 20,000 files
prepared with `prepare-drums.sh`, 298 of the 796 validation streams (37%) had
another track of the same song in the training set. Splitting by song brings
that to 0 of 821. What remains is 54 validation streams (6.6%) that are exact
copies of a drum part from a different file, since nothing deduplicates the
corpus yet. Use the song split for any comparison where a model could win by
memorising. Losses from the two kinds of split aren't comparable.

`extract --merge-tracks` (`MERGE_TRACKS=1` with `prepare-drums.sh`) writes one
stream per file, `SONG.all.tok`, instead of one per track. Use it for drums:
it stops the LSTM locking into one-drum loops in most samples
([model-core.md](model-core.md)). Merged and separate streams can't be mixed
in one directory; extraction refuses.

A larger 5,000-file subset (`data/dev5-manifest.txt`, same seed) was also
prepared: 25,349 streams, 17,786,649 notes, 256 strict parse failures, and
839,936 clamped durations. Its 90/10 split produced 22,810 training and 2,539
validation streams (`data/dev5/split.txt`); all streams passed `validate`.

A 10,000-file subset (`data/dev10-manifest.txt`) produced 50,783 streams,
36,038,635 notes, 506 strict parse failures, and 1,696,374 clamped durations.
Its split produced 45,760 training and 5,023 validation streams
(`data/dev10/split.txt`); all streams passed `validate`.

A 25,000-file subset (`data/dev25-manifest.txt`) produced 127,736 streams,
91,118,802 notes, 1,220 strict parse failures, and 4,290,780 clamped durations.
Its split produced 115,094 training and 12,642 validation streams
(`data/dev25/split.txt`); all streams passed `validate`. Token files occupy
about 1.1 GB.

A 50,000-file subset (`data/dev50-manifest.txt`) produced 254,677 streams,
182,535,790 notes, 2,431 strict parse failures, and 8,572,448 clamped durations.
Its split produced 229,222 training and 25,455 validation streams
(`data/dev50/split.txt`); all streams passed `validate`. Token files occupy
about 2.2 GB. This subset is trained with five shards to keep per-process memory
bounded (see [training.md](training.md)).

## Drums

`extract --channels drums|no-drums|all` filters by MIDI channel before
encoding (GM percussion is channel 10, zero-based 9). Drum streams use
`NoteLengths::UntilNext`: a hit's `D` is the time to the next onset (capped at
one bar, with rests beyond that) and the final hit is a 16th, because drum
note-off timing in MIDI files is arbitrary noise. `--grid N` snaps onsets to
multiples of N ticks (4 keeps 32nds and 16th triplets) and `--min-notes` skips
fragments. `scripts/prepare-drums.sh` runs the whole stage into `data/drums`.

Verified on a synthetic 300-file corpus (drums on channel 10 plus a bass line
on channel 1, PPQ 96/384/480): 300 drum streams, all valid, bass excluded. A
600-step small model reached held-out loss 1.26 and generated on-grid patterns
with simultaneous hits. This proves the wiring only; the LMD drum run is still
to do.

## Open questions

* How to treat multiple tracks and controller/meta events.
* Velocity is now retained as 8 quantized bins in vocab v2; whether instrument/
  program information should be retained remains open.
* Quantization grid size, minimum note length, and handling of notes longer
  than a bar.
* Whether the hashed split should be stratified by track length or source
  MIDI file rather than purely by stream filename.

## Acceptance criteria

* `data/dev-manifest.txt` deterministically selects ~1,000 files from a fixed
  seed.
* The dev subset extracts without a human having to intervene on bad MIDI
  files; failures are accounted for in a log.
* Every produced token stream passes the round-trip validation in
  [tokenizer.md](tokenizer.md).
