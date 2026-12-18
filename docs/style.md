# Following the input's style

If a part in some style is played into the plugin, the output should carry on
in that style. This page measures how far the plugin's four models do that,
which prompts and sampling settings help, and describes the Follow Input
switch that came out of it.

## How it's measured

`examples/style_eval.rs` takes held-out songs, gives the model the first part
of each as a prompt, generates what comes next the way the plugin does
(64-token chunks, each replaying a context from a fresh model state, density
shaping at 0, `<EOS>` restarting from `<BOS>`), and compares the output with
the song's real continuation. `scripts/style-eval.sh` runs it on all four
plugin models.

The comparison uses four features of a stretch of bars: the pitch histogram,
the onset position in 16 slots of the bar, notes per bar, and the velocity
histogram. Distances are total variation for the histograms and a capped log
ratio for density. The score is an AUC: for each song, the share of the other
songs whose real continuation is further from the output than the song's own
is. 0.5 means the output has nothing to do with its input; the real previous
bars of the same song score 0.99.

Songs are skipped 4 bars in and kept only if every bar of the input and
continuation has notes. 200 songs per run, two seeds each. The validation
sets had songs that were exact copies of training songs removed first (4% of
the melodic set). The gap between seeds is about 0.01-0.02, so differences
smaller than that are noise.

The rows:

- `prev`: the song's real previous bars, the ceiling.
- `none`: `<BOS>` only.
- `note`: what the plugin's MIDI Trigger does, one note as the seed.
- `pN`: the last N bars of input as the prompt, then the plugin's memory: each
  chunk replays the last 64 tokens.
- `pN-long`: the same, replaying 512 tokens.
- `pN-anchor`: each chunk replays the whole input prompt, then the last 64
  generated tokens. The input stays in the context.

## Results, 8 bars out, the plugin's settings

Temperature 0.9, top-k 40, top-p 0.92, repetition penalty 1.08. AUC:

| Row | Drum LSTM | Drum transformer | Melodic LSTM | Melodic transformer |
|---|---|---|---|---|
| prev | 0.990 | 0.990 | 0.994 | 0.994 |
| none | 0.482 | 0.507 | 0.492 | 0.522 |
| note | 0.630 | 0.610 | 0.601 | 0.585 |
| p1 | 0.896 | 0.812 | 0.835 | 0.787 |
| p2 | 0.896 | 0.808 | 0.832 | 0.792 |
| p4 | 0.900 | 0.808 | 0.840 | 0.801 |
| p8 | 0.899 | 0.804 | 0.838 | 0.804 |
| p8-long | 0.882 | 0.824 | 0.856 | 0.794 |
| p8-anchor | 0.905 | 0.823 | 0.862 | 0.802 |

The one-note trigger barely follows anything (0.59-0.63). Real input bars
take it to 0.79-0.90. One bar is as good as eight, because after the first
chunk the 64-token replay has forgotten anything older than about a bar.

## Sampling settings, 8 bars out, p8 / p8-anchor

| Setting | Drum LSTM | Drum transformer | Melodic LSTM | Melodic transformer |
|---|---|---|---|---|
| plugin (T 0.9, penalty 1.08) | 0.899 / 0.905 | 0.804 / 0.823 | 0.838 / 0.862 | 0.804 / 0.802 |
| temperature 0.7 | 0.913 / 0.910 | 0.855 / 0.866 | 0.848 / 0.859 | 0.805 / 0.819 |
| temperature 1.1 | 0.868 / 0.890 | 0.733 / 0.730 | 0.813 / 0.846 | 0.755 / 0.768 |
| penalty 1.0 | 0.904 / 0.902 | 0.858 / 0.867 | 0.853 / 0.866 | 0.826 / 0.838 |

Penalty 1.0 helps every model, the transformers most (drum transformer 0.80
to 0.86). Temperature 0.7 helps the drum transformer; 1.1 is worse everywhere.

## Longer output and short prompts, 16 bars out

Drifting away from the style shows over longer stretches. With 8 input bars:

| Row | Drum LSTM | Drum transformer | Melodic LSTM | Melodic transformer |
|---|---|---|---|---|
| note | 0.658 | 0.596 | 0.636 | 0.574 |
| p8 | 0.876 | 0.755 | 0.805 | 0.743 |
| p8-long | 0.856 | 0.776 | 0.808 | 0.735 |
| p8-anchor | 0.910 | 0.789 | 0.837 | 0.716 |

The plugin can't replay 8 bars before every chunk on a slow machine, so the
prompt sizes it can afford were measured too, at penalty 1.0:

| Row | Drum LSTM | Drum transformer | Melodic LSTM | Melodic transformer |
|---|---|---|---|---|
| note | 0.649 | 0.625 | 0.596 | 0.574 |
| p1 | 0.889 | 0.850 | 0.796 | 0.775 |
| p1-anchor | 0.918 | 0.848 | 0.816 | 0.754 |
| p2 | 0.896 | 0.863 | 0.821 | 0.771 |

Anchoring keeps the LSTMs closer to the input (drums 0.89 to 0.92, melodic
0.80 to 0.82, and 0.84 with a 2-bar anchor). For the transformers it makes no
difference on drums and is 0.02 worse on melodic, about the gap between seeds.
Replaying more history (`-long`) isn't a fix: it hurts the drum LSTM and is
mixed elsewhere. The transformers lose more of the style over 16 bars than the
LSTMs whatever the prompt.

Across all of it, velocity and onset position stay furthest from the real
music (per-feature AUCs of 0.59-0.68 for velocity and 0.54-0.76 for onset
slot, against 0.72-0.97 for pitch), and the
models play a little busier than the input (about 21 notes a bar on drums
against 18.7).

## Follow Input

The plugin's Follow Input switch (off by default) does the `pN-anchor` row
live. `src/follow.rs` holds the logic:

- The audio thread stamps each note played in on the input channel (subject
  to the velocity gate) with the generator's stream tick and passes it to the
  worker through a second lock-free ring, along with the tick it has heard up
  to.
- Before each chunk the worker takes the last Follow Bars whole bars that have
  been heard, moves them on by whole bars so they end where the voice carries
  on (beat positions stay the same), and encodes them with a note added at
  the end and cut off at its pitch token, so the last duration runs to the
  join. The prompt is cut to the model's 64-token context by dropping the
  earliest notes.
- The chunk's context is that prompt, then the voice's last 64 generated
  tokens, starting at a note or rest.
- While there is input to follow, it replaces the one-note trigger. With no
  input in the window, the voice keeps its usual prompt. The status strip
  shows "following input" and the worker prints a line when it starts and
  stops.

Follow Bars defaults to 2: it helps the melodic models, and busy drums get cut
to about a bar by the 64-token limit anyway. The repetition penalty stays at
the plugin's default of 1.08, but 1.0 follows the input better on every model.

`scripts/host-test.sh` now has a `follow` scenario: the test host turns Follow
Input on and plays a groove of hats on eighths, kick and snare. In one short
run (about 4 bars), 72 of the output notes were on those three drums against
55 with Follow Input off. That's one run and only shows it's wired up; the
table above is the measurement.

In REAPER (driven through reapy), a groove of ride on eighths, kick and
rimshot was sent from one track to the plugin on another and the plugin's MIDI
output recorded. Single runs vary a lot: one LSTM run went from 29% of its
notes on the input's three drums to 58% with Follow Input on, another played
mostly the second ride cymbal (59) instead, and the transformer moved from 35%
to 41% over 28 bars. Those runs also showed a separate fault: with two stacked
voices, one voice could run bars ahead of the other, and because the note ring
is read in order the other voice's notes came out late in clumps. That is
fixed (see AGENTS.md); the REAPER runs above were before the fix.

After the fix, 24 bars per run, counting from bar 5, share of output notes on
the input's three drums:

| Model, seed | Follow Input off | Follow Input on |
|---|---|---|
| transformer, 42 | 22% | 53% |
| transformer, 777 | 35% | 19% |
| LSTM, 42 | 41% | 70% |
| LSTM, 777 | 24% | 32% |

Three of four runs move toward the input; the other one played cabasa and
tambourine (69, 54), which the drum models tend to put with a ride pattern.
Playing the same drums is only part of following a style, and four runs are
few, so the held-out tables above are the measurement; these show it works in
a host.

To rerun:

```sh
DRUM_VAL=<drum val-tokens> MELODIC_VAL=<melodic val-tokens> scripts/style-eval.sh
target/release/examples/style_eval plugin/sp-midi-vst3/assets/lstm.safetensors <val> \
  --bars 16 --penalty 1.0 --rows note,p1,p1-anchor,p2,p2-anchor
```

Each setting runs as its own process, so the script uses as many cores as it
has settings.
