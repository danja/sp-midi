# How the rule-based accompanist works

The rules work out which chord and key fit what you play, then only let one of the
plugin's melodic models play notes that belong to them. The rules decide which notes are
allowed. The model decides which of those to play, when, how long and how loud.

Each added part (bass, chords or melody) has its own copy of the model. It needed no
training, because it's the melodic model already in the plugin: the LSTM or the
transformer, whichever Model is set to. Any model in the event format that can play
token by token will do. The code is `HarmonyFollow` in `src/parts/harmony.rs`, and
[accompany.md](accompany.md) covers the rest of the accompaniment work.

![Your part goes to the chord and key finder, which limits the bass, chords and melody models](accompany-rules.svg)

Only the parts you add are played. The part you play yourself is always left out.

## Finding the chord and key

Every half beat, the rules add up how long each of the 12 pitch classes sounded in
your part. Octaves don't matter. A note counts for at least an eighth of a beat and at
most two beats, so one long note can't drown out the rest.

For the key, all 12 major scales are scored on about the last four bars. A minor key
counts as its relative major, since the two share the same notes. The highest score wins.

| Key score | Points |
|---|---|
| Share of the sound that is in the scale | 0 to 1 |
| Share on its 1st, 5th and 6th notes, which tell it from similar keys | up to 0.15 |
| Same key as before | 0.05 |

For the chord, all 12 major and 12 minor triads are scored on two beats of input. Again
the highest wins.

| Chord score | Points |
|---|---|
| Share of the sound that is in the chord | 0 to 1 |
| Share on the chord's root | up to 0.2 |
| All three notes are in the key | 0.3 |
| You are playing the bass, and your longest note is the root | 0.3 |
| It is the I, IV or V chord | 0.05 |
| Same chord as before | 0.05 |

For example, say the key is C major and your bass part holds an A. A minor scores 1.8
(1 + 0.2 + 0.3 + 0.3), A major 1.5 and F major 1.35, so A minor wins. If you stop
playing, the last chord and key stay in force.

## Choosing the notes

The model gives a probability to every possible next step: a note, a rest, a length or a
velocity. The rules strike out the notes that don't fit, and the plugin samples from
what is left using Temperature, Top K and Top P.

| Part | Notes allowed | Range (middle C = C4) | Several notes at once |
|---|---|---|---|
| Bass | the chord's three notes | E1 to D#3 | no |
| Chords | the chord's three notes | D3 to C#5 | up to 5 |
| Melody | the whole scale | D4 to C#6 | no |

Two more limits apply. A part has to open with a note, so it doesn't come in late after a
long rest. No note or rest step lasts longer than two beats, so a part can't sit on an
old chord for long.

## Live and Loop

The rules are the same in both modes. What changes is which two beats of input the chord
comes from.

Live uses the latest two beats it has heard in full. The plugin prepares notes about
0.35 s ahead, so at 120 BPM those two beats end a beat before the notes being chosen. When
you change chord, the accompaniment follows a little late.

Loop listens to the loop once without playing. After that it knows what is coming, so the
chord comes from the same half bar it is about to play over. A one-bar loop gets less
warning than longer ones, because the rules can only see to the end of the current half
beat.

## How well it does

It fits the song much better than chance, but well short of the real parts. "Fit" is the
share of its notes, by length, that use a pitch class the song's own parts play in the
same half bar. This is over 8 bars from each of 200 songs kept out of training, at
Temperature 0.9 (`examples/accompany_eval.rs`).

| You play | Mode | Fit, LSTM | Fit, transformer | Another song's parts |
|---|---|---|---|---|
| Melody | Live | 52% | 52% | 30% |
| Bass | Live | 57% | 57% | 32% |
| Chords | Live | 42% | 42% | 24% |
| Melody | Loop | 58% | 57% | 30% |
| Bass | Loop | 62% | 62% | 32% |
| Chords | Loop | 46% | 47% | 24% |

There is nothing between the two models here, as the rules set the harmony. The
transformer strikes more chord notes when it plays live, 18-20 a bar against 15 for the
LSTM and 10.8 in real songs. It is also slower. Half a beat of bass and chords takes it
9 ms on average and 33 ms at worst, against 0.4 and 1.2 ms for the LSTM, on a desktop PC
that was also training a model. At 120 BPM half a beat lasts 250 ms, so both keep up.

This measures harmony only. Nobody has judged by ear yet whether it sounds good.

## Where it falls short

The model never hears your part, so it can't follow your groove or leave room for your
phrases. The added parts share a chord but don't hear each other either, so bass and
chords can clash in rhythm.

It only knows major and minor triads in a major scale and its relative minor. Sevenths,
diminished chords and blues notes get rounded to the nearest of those. One held melody
note tends to be taken as the chord's root: in C major, a lone E gives E minor (1.5)
over C major (1.35).

It is too busy. It plays about 6 bass notes a bar where real songs have 4.3, and 6-7
melody notes where they have 4.4. Density and Repetition Penalty do nothing with the
rules at the moment.
