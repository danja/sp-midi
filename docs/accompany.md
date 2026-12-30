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

`HarmonyFollow` works out the chord and key from the input and lets the plugin's
melodic LSTM play, limited to notes that fit. It needs no training of its own.

| mode | input | output | fit | AUC | clash |
|---|---|---|---|---|---|
| | melody | the real parts | 0.99 | 1.00 | 4.0% |
| | melody | another song's | 0.30 | 0.51 | 15.6% |
| live | melody | rules | 0.52 | 0.81 | 4.9% |
| live | bass | rules | 0.56 | 0.83 | 4.8% |
| live | chords | rules | 0.42 | 0.79 | 5.5% |
| loop | melody | rules | 0.57 | 0.85 | 2.6% |
| loop | bass | rules | 0.61 | 0.89 | 3.3% |
| loop | chords | rules | 0.46 | 0.85 | 4.8% |

Knowing what comes next is worth 0.04-0.05 in fit. The rules play more bass and
melody than the real parts do: 6 bass notes a bar against 4.3, and 6 melody notes against
4.4.
