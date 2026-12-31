# Density: making the model play more often

The plugin's **Density** knob now acts on the model while it samples
(`src/density.rs`); nothing is added afterwards. The model still chooses every
pitch, drum and velocity; Density only limits how long it may wait.

## Mechanisms

- **Cap** (plugin and CLI default): note and rest lengths above a cap are
  masked out of sampling. The cap halves every quarter of the knob: half bar
  at 0.25, beat at 0.5, 8th at 0.75, 16th at 1.
- **Tilt** (`--density-mode tilt`): exponential tilting of the next-token
  distribution, `p'(x) ∝ p(x)·exp(β·f(x))`. Lengths above a 16th lose β nats
  per doubling (β = 1.5 × density), rests and `<EOS>` are disfavoured, and the
  same-onset prefix `S` (simultaneous hits) is favoured.
- **Infill** (`src/infill.rs`, library only): the earlier rule-based
  approach, adding Euclidean fills after generation.

## Comparison

`cargo run --release --example density_eval -- CHECKPOINT`: Lakh-sample
drum model (candle, 10k steps), 16 samples × 896 tokens per setting,
temperature 0.8, penalty 1.0. "logp/tok" is the mean log-probability the
*unshaped* model assigns to the generated tokens: how far shaping pushes it
from its own style (unshaped sampling: −0.572).

| setting | notes/abar | grid | polyphony | rep lag 1 / 4 | logp/tok |
|---|---|---|---|---|---|
| off | 9.0 | 0.82 | 1.23 | 0.66 / 0.63 | −0.572 |
| cap 0.25 | 9.4 | 0.86 | 1.22 | 0.71 / 0.67 | −0.565 |
| cap 0.50 | 12.5 | 0.86 | 1.22 | 0.65 / 0.58 | −0.519 |
| cap 0.75 | 15.2 | 0.84 | 1.27 | 0.58 / 0.46 | −0.540 |
| cap 1.00 | 20.9 | 0.83 | 1.35 | 0.47 / 0.38 | −0.576 |
| tilt 0.25 | 16.8 | 0.85 | 1.32 | 0.58 / 0.56 | −0.590 |
| tilt 0.50 | 23.1 | 0.79 | 1.59 | 0.27 / 0.20 | −0.688 |
| tilt 1.00 | 25.4 | 0.81 | 1.70 | 0.27 / 0.20 | −0.759 |
| infill 0.50 | 13.2 | 0.80 | 1.13 | 0.75 / 0.70 | n/a |
| infill 1.00 | 16.7 | 0.82 | 1.10 | 0.77 / 0.71 | n/a |
| data | 18.8 | 0.86 | 1.96 | 0.68 / 0.70 | |

- **Cap** gives a smooth, monotonic knob (9 → 21 notes per active bar, data
  18.8), keeps the grid, and the output stays as plausible to the unshaped
  model as its own samples. Repetition falls gradually as density rises.
- **Tilt** is steep: most of its effect arrives by 0.25 and it saturates
  around 23-25. It's the only method that adds simultaneous hits (polyphony
  towards the data's 1.96), but above 0.25 grooves stop repeating and the
  output drifts from the model's style. A first version (β up to 3, also
  rewarding lengths under a 16th) machine-gunned 1-tick notes; hence the
  one-sided, gentler bias.
- **Infill** keeps repetition best, but only adds lone ghost notes
  (polyphony drops) that the model didn't choose.
- Single samples vary a lot: per seed, density can even fall when the cap
  sends the model down a different path. Judge settings on averages.

The plugin's default Density is now 0 (the model's own density).

## Below 0: playing sparser (12 December 2026)

Density now runs from -1 to 1. Below 0 the cap becomes a floor: durations
shorter than it are masked out, so the next event has to wait. The floor is a
16th at -0.25, an 8th at -0.5, a beat at -0.75 and a half bar at -1. Hits that
start together (`S`) are still allowed. The tilt changes sign as well, favouring
long lengths and rests and disfavouring `S`, but leaves `<EOS>` alone.

`density_eval --sparser --no-infill --plugin-sampling --samples 32` (temperature
0.9, penalty 1.08) on the plugin's models, notes per active bar and empty-bar
share. The melodic LSTM is the context 128 one, in the plugin since 31 December:

| setting | drum LSTM | drum transformer | melodic LSTM |
|---|---|---|---|
| off | 7.5, 0.02 | 13.4, 0.01 | 5.9, 0.10 |
| floor -0.25 | 11.6, 0.01 | 11.0, 0.01 | 4.7, 0.05 |
| floor -0.50 | 10.1, 0.02 | 10.2, 0.01 | 5.3, 0.04 |
| floor -0.75 | 4.9, 0.01 | 4.5, 0.06 | 4.6, 0.13 |
| floor -1.00 | 2.3, 0.01 | 2.9, 0.04 | 2.6, 0.32 |
| tilt -0.25 | 6.9, 0.24 | 7.1, 0.42 | 2.7, 0.63 |
| tilt -0.50 | 4.1, 0.66 | 1.9, 0.91 | 1.9, 0.94 |
| tilt -1.00 | 1.3, 0.95 | 1.1, 0.98 | 1.5, 0.98 |

The floor thins the part out while it keeps playing: almost no bars go empty
except for the melodic LSTM near -1,
and the 16th-grid share rises (0.95-1.00 for the drums), since only the longer,
on-grid lengths are left. Most of the effect comes between -0.5 and -1, because
durations are coarse buckets. Negative tilt mostly makes silence, with whole
bars empty, so the plugin and the browser version use the floor, as their
`Cap` mode already does above 0.

The drum LSTM's "off" figure is low against the other runs of this model
(12.5 notes per active bar in `plugin_eval`), which puts its -0.25 and -0.5
rows above it. Over 32 samples a few that stick on one drum move the mean a
lot, so read the trend, not single rows. The floor doesn't limit chords, so
melodic polyphony goes up at some settings (2.14 at -0.5 against 1.60).
