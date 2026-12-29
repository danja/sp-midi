# Piano from MAESTRO

[MAESTRO v3](https://g.co/magenta/maestro-dataset) is 1,276 recordings of piano
competition performances, about 199 hours, captured as MIDI from the piano
itself. The aim is a Piano part in the plugin. So far there is a token format and
prepared data. No full model has been trained yet, and the plugin has no Piano
part.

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

## Next

`bash scripts/train-maestro.sh` trains the 1.2M transformer (context 256, time
heads) and an LSTM on the GPU. After that comes a run that starts from Lakh
melodic parts written in the performance format, to see if the head start
lasts.

The plugin and `src/session.rs` still use the event format's decoder, sampler
and Density directly, so they need to go through the `Codec` interface before a
piano model can play. The part won't follow the host's bars, and plays at the
recorded speed when the host is at 120 BPM.

## Licence

MAESTRO is CC BY-NC-SA 4.0, and models trained on it are published under the same
licence, not the MIT licence of the code. The README has the details.
