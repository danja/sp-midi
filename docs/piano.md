# Piano from MAESTRO

[MAESTRO v3](https://g.co/magenta/maestro-dataset) is 1,276 recordings of piano
competition performances, about 199 hours, captured as MIDI from the piano
itself. The plugin's Piano part plays a transformer and an LSTM trained on it.

## What the event format loses

Every file says 120 BPM, but the players weren't following a click: onsets fall
evenly across that beat, 12.5% in each eighth of it. So there are no bars to
learn, and a tick (96 per quarter) is just 5.2 ms.

The event format cuts each note at the next onset. That is fine for drums and
single lines, but here 42% of notes run past the next onset. It also ignores the
sustain pedal, which makes 65% of notes ring on after the key is released.

`--codec performance` (`src/codec/performance.rs`) has separate tokens for time
and note length. `T1` to `T96` move time on in steps of 2 ticks (10.4 ms), and
`N V D` is a note that doesn't move time, so notes can overlap. There are 32
velocities instead of 8. The grammar gives each gap one spelling and keeps
simultaneous notes in rising pitch. `extract --sustain` turns the pedal into
longer notes: a note lasts until the pedal comes up or the key is struck again.

On the 137 validation files:

| format | tokens per note | notes sounding on average | mean note length |
|---|---|---|---|
| event, `--grid 4` | 4.17 | 0.87 | 96 ms |
| performance, `--sustain` | 3.83 | 4.74 | 516 ms |

Measured over all the source files with the pedal applied, 4.97 notes sound at
once.

## Data

```sh
bash scripts/prepare-maestro.sh
```

This keeps MAESTRO's own split: 962 training files, 137 validation and 177 test.
The training files are few, 5.65M notes, so each is written 12 times: once in
every key from 5 semitones down to 6 up, seven of them 5% faster or slower
(`extract --variants`). That gives 11,544 streams with 67.8M notes in 968 MB
(all three sets). The held-out files are only written as played.

## A first check

These are short CPU runs to see if it's worth GPU time, one seed each, with the
event format, context 64 and the unaugmented training files. Loss is per token
on the MAESTRO validation files.

| model | loss |
|---|---|
| melodic LSTM from the plugin | 1.976 |
| melodic transformer from the plugin | 1.829 |
| the same, 325 more steps on MAESTRO | 1.700 |
| the same shape from random weights, 330 steps | 2.044 |

The melodic transformer gets 1.140 on its own Lakh validation set, so piano
is different material for it. Starting from Lakh is ahead after 300 steps, which
says nothing about where 60,000 would end up. Losses here can't be compared
with the performance format's, since the tokens differ.

An 800-step run of a small transformer in the performance format only checked
that training, generation and MIDI output work. The first note came after more
than two seconds of silence, as the recordings start with one too.

## The trained models

`bash scripts/train-maestro.sh` trained both on an NVIDIA card on 2026-12-29,
60,000 steps each and one seed each. The transformer (1.2M parameters, context
256, 4 time heads, batch 16) took about 65 minutes and the LSTM (2 layers of 192,
context 128, batch 64) about two hours. Loss is per token over 400 random batches
of 16 windows. The standard error is 0.003, which covers the choice of windows but
not the training seed.

| model | file | validation | test |
|---|---|---|---|
| transformer | 4.9 MB | 2.088 | 2.013 |
| LSTM | 2.3 MB | 2.323 | 2.264 |

Training loss had nearly levelled off for both, at 1.96 and 2.23 over the last
5,000 steps.

## Falling silent

The first samples from the transformer often stopped playing. At Temperature 0.9
and Repetition Penalty 1.0, 60% of the bars in the median 4,096-token sample were
empty. The model was repeating `T96`, up to 208 times in a row, which is more than
three minutes. Each long shift makes another one likelier. In the validation
recordings only 424 of 638,788 gaps (0.07%) take four shifts or more, and the
longest takes 22.

`src/play.rs` now allows three shifts in a row at most, so a gap stays under 3 s at
120 BPM. This is in the sampler the plugin uses. `sp-midi generate` doesn't have
the limit and can still fall silent.

## Samples next to the recordings

Medians from `examples/plugin_eval.rs` with `--keep-state` and the limit in place.
"Key" is the share of notes in the best-fitting major scale, and "sounding" the
notes sounding on average. The recordings are the first tokens of each validation
file, cut to the same length.

896 tokens, 32 samples:

| model | temperature, penalty | notes per bar | key | sounding | note length |
|---|---|---|---|---|---|
| recordings | | 14.2 | 0.90 | 3.79 | 564 ms |
| transformer | 0.9, 1.08 | 20.7 | 0.80 | 3.47 | 310 ms |
| transformer | 0.8, 1.0 | 11.7 | 0.94 | 3.45 | 673 ms |
| transformer | 0.9, 1.0 | 17.8 | 0.94 | 3.36 | 407 ms |
| transformer | 1.0, 1.0 | 13.9 | 0.87 | 3.57 | 594 ms |
| LSTM | 0.9, 1.08 | 14.8 | 0.81 | 4.08 | 561 ms |
| LSTM | 0.8, 1.0 | 11.8 | 0.90 | 4.03 | 731 ms |
| LSTM | 0.9, 1.0 | 11.7 | 0.85 | 3.98 | 712 ms |
| LSTM | 1.0, 1.0 | 17.4 | 0.85 | 4.13 | 538 ms |

4,096 tokens, 16 samples for the transformer and 32 for the LSTM:

| model | temperature, penalty | notes per bar | empty bars | key | sounding | note length |
|---|---|---|---|---|---|---|
| recordings | | 16.1 | 0% | 0.84 | 4.40 | 520 ms |
| transformer | 0.9, 1.08 | 17.4 | 0% | 0.68 | 3.40 | 383 ms |
| transformer | 0.9, 1.0 | 18.1 | 2% | 0.83 | 3.23 | 375 ms |
| transformer | 1.0, 1.0 | 15.1 | 3% | 0.80 | 3.42 | 393 ms |
| LSTM | 0.9, 1.08 | 16.7 | 0% | 0.70 | 3.59 | 436 ms |
| LSTM | 0.8, 1.0 | 11.5 | 4% | 0.77 | 3.82 | 654 ms |
| LSTM | 0.9, 1.0 | 13.6 | 2% | 0.75 | 3.82 | 530 ms |
| LSTM | 1.0, 1.0 | 19.8 | 0% | 0.73 | 3.50 | 362 ms |

The plugin's default Repetition Penalty of 1.08 is wrong for piano: it pushes the
model off the notes it has already used, so it drifts out of key. At 1.0 the
transformer stays in key as well as the recordings do over the longer samples.
The LSTM wanders more. Both sound fewer notes at once than the recordings over
the long samples. Notes per bar and note length move
around between settings without a pattern, so small differences there are
probably noise; the sampling wasn't repeated with a second set of seeds. None of
this measures phrasing or form.

## In the plugin

Part has a Piano choice, for both Models. Use Voice Stack 1 and Repetition Penalty
1.0. The part doesn't follow the host's bars, as there are none in the data, and
plays at the recorded speed when the host is at 120 BPM. The browser
version has it too, as a part of its own, and sets the tempo to 120 and the penalty
to 1.0 when Piano is picked.

`src/play.rs` holds what live playing needs from a token format, so the plugin and
`src/session.rs` no longer depend on the event format. The drum and melodic models
give the same output as before. If a key is struck again while its last
note is still held, the plugin now ends the old note first, for every part.

It has been run in the test host (`scripts/host-test.sh`) but not in a DAW.

## Next

A run that starts from Lakh melodic parts written in the performance format, to see
if the head start lasts.

## Licence

MAESTRO is CC BY-NC-SA 4.0, and models trained on it are published under the same
licence, not the MIT licence of the code. The README has the details.
