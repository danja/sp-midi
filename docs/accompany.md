# Accompaniment: bass, chords and melody together

You play one part and the plugin adds the others: bass and chords under a melody,
a melody over chords, and so on in every direction. This page covers how it is
built, the data, and how well it works.

## The pieces

They are in `src/parts/` and only know each other through small interfaces, so one
can be swapped or added without touching the rest.

| piece | what it decides | now |
|---|---|---|
| `Role` | who plays what | bass, chords, melody |
| `InputMode` | how much of the input is known, and when | `Live`, `Loop` |
| `Accompanist` | which notes go with it | `HarmonyFollow` (rules), `ModelAccompanist` (trained) |
| `Band` | runs any accompanist in any mode, frame by frame | |

A frame is half a beat. For each one the `Band` asks the mode for a *lead*: how many
frames ahead of the notes being made up the input is known.

`Live` is playing along. The plugin has to have notes ready about 0.35 s early, so at
120 BPM the last complete input frame is three before the one being made: a lead
of -3. The accompanist has to guess where the music is going. `Loop` is for input
that repeats every few bars. It listens once through, and from then on knows what is
coming, which is a lead of 8, or one bar. A new way of playing is another `InputMode`
that gives its own lead and notes.

## Data

```sh
bash scripts/train-parts.sh    # prepares data/parts, then trains
```

`sp-midi extract-parts` looks for a bass, chords and a melody in every file in Lakh,
going by the General MIDI program, the track name, how many notes start together
and how high they are (`src/parts/label.rs`). Each role gets one instrument. It
keeps files in 4/4 with all three in at least 16 bars.

| | files |
|---|---|
| in Lakh | 178,561 |
| unreadable | 8,694 |
| not 4/4 throughout | 42,117 |
| without all three parts | 67,551 |
| the same bass line as another file | 25,982 |
| used: training, held out | 19,400 and 386 |

The rest were left over after the 20,000 songs asked for. Lakh has the same song
many times over, so files sharing a quarter or more of their 12-note bass phrases
with an earlier one are dropped, in any key. Another 214 held-out songs
went because a training song shared a phrase with them.

The labels are guesses. Of a sample of 12,000 files, 2,037 name a melody track. With
the names taken away, the rules pick the same instrument in 69% of those and
another one in 25% (`examples/label_check.rs`).

## The `frames` codec

```text
<BOS> F0 L-3 G4 W3 M72 D9 GO B36 D9 V5 C60 D11 V5 C64 D11 V5 F1 GO F2 ...
```

Each frame shows the given notes first, then `GO`, then the notes to make up. Each bar
starts with the lead (`L`), the given roles (`G`) and the wanted ones (`W`). `M72` is a
melody note and `B36` a bass note. Training picks these at random for each stream,
so one model learns every direction and both modes. It is only scored on what comes
after `GO`. Live playing writes its frames with the same function as the training
data (`FramesCodec::open_frame`).

## How it is measured

`examples/accompany_eval.rs` plays held-out songs through a `Band` with the plugin's
timing and compares the output with the song's own parts, over 8 bars of 200 songs.
"Fit" is the share of the output, by note length, whose pitch class the real parts
also play in that half bar. AUC is how often the output is closer to its own
song than to another one. "Clash" is the share that sounds a semitone away from
an input note.

`HarmonyFollow` works out the chord and key from the input and lets one of the plugin's
melodic models play, limited to notes that fit. It needs no training of its own.
[accompany-rules.md](accompany-rules.md) explains it step by step.

| mode | input | output | fit | AUC | clash |
|---|---|---|---|---|---|
| | melody | the real parts | 0.99 | 1.00 | 4.0% |
| | melody | another song's | 0.30 | 0.51 | 15.6% |
| live | melody | rules, LSTM | 0.52 | 0.81 | 4.2% |
| live | melody | rules, transformer | 0.52 | 0.84 | 5.3% |
| live | bass | rules, LSTM | 0.56 | 0.85 | 4.5% |
| live | bass | rules, transformer | 0.57 | 0.88 | 4.9% |
| live | chords | rules, LSTM | 0.41 | 0.77 | 5.8% |
| live | chords | rules, transformer | 0.42 | 0.77 | 6.2% |
| loop | melody | rules, LSTM | 0.57 | 0.85 | 2.6% |
| loop | melody | rules, transformer | 0.57 | 0.86 | 2.6% |
| loop | bass | rules, LSTM | 0.61 | 0.89 | 3.5% |
| loop | bass | rules, transformer | 0.62 | 0.91 | 3.0% |
| loop | chords | rules, LSTM | 0.46 | 0.84 | 4.4% |
| loop | chords | rules, transformer | 0.47 | 0.85 | 4.7% |

Knowing what comes next is worth 0.04-0.06 in fit. The rules play more than the real
parts do: 5-6 bass notes a bar against 4.3, and 6-8 melody notes against 4.4.

At first a part could add notes to one chord without end. Time stood still for it, it
fell behind and its notes were lost: with a melody or bass as input, 22-24% of bars in
the added parts were empty with the transformer playing live, and 9% with the LSTM.
Chords now stop at five different notes, no part is silent for a bar live, and
the transformer takes 9 ms for half a beat in place of 97.

## The trained model

`scripts/train-parts.sh` trains a transformer with 1.24 million parameters, 512 tokens
of context and 4 time heads for 60,000 steps, about 3.7 hours on the GPU. It learned to
listen. `examples/parts_loss.rs` scores the same made-up notes of 200 held-out songs
twice, after the song's own input and after another song's. The gain is the difference
in loss per token, with its standard error.

| mode | input | own input | another song's | gain | songs where its own is better |
|---|---|---|---|---|---|
| live | melody | 0.858 | 0.867 | 0.009 (0.001) | 70% |
| live | bass | 0.980 | 0.989 | 0.009 (0.001) | 76% |
| live | chords | 1.050 | 1.072 | 0.022 (0.003) | 85% |
| loop | melody | 0.848 | 0.899 | 0.052 (0.004) | 92% |
| loop | bass | 0.945 | 1.038 | 0.093 (0.005) | 97% |
| loop | chords | 1.014 | 1.169 | 0.155 (0.007) | 98% |

Live, where it has to guess a beat and more ahead, the input is worth only 1-2% of the
loss. In a loop it is worth 6-13%. `sp-midi evaluate` can't show this: it draws
different windows from the two sets, and the noise is larger than the gain.

Playing, it loses to the rules everywhere, over the same 200 songs as above. The rules here
used the melodic LSTM that was in the plugin until 31 December, which did about the same:

| mode | input | fit, trained | fit, rules (LSTM) | clash, trained | clash, rules | empty bars, trained | empty, rules |
|---|---|---|---|---|---|---|---|
| live | melody | 0.35 | 0.52 | 8.1% | 5.1% | 39% | 0% |
| live | bass | 0.32 | 0.57 | 9.8% | 5.2% | 52% | 0% |
| live | chords | 0.30 | 0.42 | 7.8% | 5.5% | 44% | 0% |
| loop | melody | 0.45 | 0.58 | 7.4% | 2.6% | 15% | 1% |
| loop | bass | 0.44 | 0.62 | 7.2% | 3.2% | 28% | 0% |
| loop | chords | 0.40 | 0.46 | 6.7% | 4.8% | 24% | 0% |

Real parts are empty in 4-7% of bars, so the trained model falls silent far too often.
A song where it plays nothing counts as a fit of 0, which is part of the gap but not all
of it: its notes clash more as well. When it does play in a loop, it keeps closer to
the real number of notes than the rules do. Fit went up by only 0.01-0.06 between steps
30,000 and 60,000, and down by 0.02 live with chords as input (the first check was on 60
songs), so more steps alone don't look like the answer.

So the plugin has the rules only, and the trained weights aren't in the repository.
`ModelAccompanist` stays in the library for the next attempt. Not tried yet: finding out
why it goes quiet, limiting its notes to the chord as the rules do, and better melody
labels.

## In the plugin

Accompany is Off, Live or Loop, with Loop Bars for the length of the loop. Input Is says
which part you play, and Add Bass, Add Chords and Add Melody pick the others. Bass goes
out on Output Channel, chords on the next and melody on the one after. Model picks the
melodic model that plays, and Density thins the parts out or fills them in: about -0.2 to
-0.35 is closest to real songs ([accompany-rules.md](accompany-rules.md)).

A DAW that loops moves its position back at the end of the loop. The band plays straight
through a jump of a whole number of loops (or bars, live), because a restart would make
the first beat late. `scripts/host-test.sh` covers this with its `accompany` scenario. It
hasn't been tried in a DAW, and nobody has listened to it yet.
