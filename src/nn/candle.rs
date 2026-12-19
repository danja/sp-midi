//! Transformer core on candle: pre-norm blocks, rotary positions (RoPE),
//! weight-tied input/output embeddings, and a key-value cache for streaming.
//!
//! Hyperparameters come from [`ModelConfig`] (context, embedding, layers,
//! heads, head size), so a run can be repeated on femtoGPT with the same
//! shape. Checkpoints are `model.safetensors` plus the `model.json` config
//! (with `"core": "candle"`) and `model.train.json` (optimizer step).
//!
//! Because positions are relative (RoPE), the cache can drop its oldest
//! entries as the stream moves on: each new token costs one position, not a
//! recompute of the whole window.

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{loss::cross_entropy, ops::softmax, Init, Linear, VarBuilder, VarMap};
use std::fs;
use std::path::Path;

use super::candle_train::{self, CandleTrainable};
use super::time_rope::{self, TickTracker};
use super::{config_path, Core, IncrementalModel, LanguageModel};
use crate::codec::Codec;
use crate::model::ModelConfig;
use crate::train::{EvaluateOptions, TrainOptions};

/// Rotary tables cover this many positions; past it the cache is rebuilt
/// from the last window (rare: 16k tokens is several minutes of music).
const MAX_POSITIONS: usize = 1 << 14;
const ROPE_BASE: f32 = 10_000.0;
/// GPT-2 initialisation: weights ~ N(0, 0.02); projections back into the
/// residual stream are further scaled by 1/sqrt(2 * layers). candle's default
/// (Kaiming-uniform) linears start ~25x larger than the embeddings, which buries
/// token identity in the residual stream and slows learning several-fold.
const INIT_STD: f64 = 0.02;

/// Periods (ticks at 96 per quarter) of the phase features: 16th, 8th, beat,
/// half bar, bar, 2 bars, 4 bars (bar periods assume 4/4 from the song start).
const PHASE_PERIODS: [u64; 7] = [24, 48, 96, 192, 384, 768, 1536];

/// Song time after each token, from the codec's stream decoder (it restarts at
/// every `<BOS>`/`<EOS>`). Feature `i` describes where the stream stands once
/// token `i` has been read, which is where the next token will act.
pub fn token_ticks(codec: &dyn Codec, tokens: impl IntoIterator<Item = usize>) -> Vec<u64> {
    let mut tracker = TickTracker::new(codec.spec().build().expect("codec rebuilds"));
    tokens
        .into_iter()
        .map(|token| tracker.push(token))
        .collect()
}

/// `[sin, cos]` of each period's phase, `(batch, time, 2 * periods)`.
fn phase_tensor(ticks: &[u64], batch: usize, device: &Device) -> Result<Tensor> {
    let mut values = Vec::with_capacity(ticks.len() * 2 * PHASE_PERIODS.len());
    for &tick in ticks {
        for period in PHASE_PERIODS {
            let angle = std::f32::consts::TAU * (tick % period) as f32 / period as f32;
            values.push(angle.sin());
            values.push(angle.cos());
        }
    }
    Ok(Tensor::from_vec(
        values,
        (batch, ticks.len() / batch, 2 * PHASE_PERIODS.len()),
        device,
    )?)
}

/// LayerNorm from plain tensor ops. candle_nn's `LayerNorm` runs a fused
/// kernel without a backward pass on contiguous input, which silently stops
/// gradients: with it, only the embeddings trained.
struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    fn new(size: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get_with_hints(size, "weight", Init::Const(1.0))?,
            bias: vb.get_with_hints(size, "bias", Init::Const(0.0))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let centred = x.broadcast_sub(&mean)?;
        let variance = centred.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = centred.broadcast_div(&(variance + 1e-5)?.sqrt()?)?;
        Ok(normed
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?)
    }
}

/// Rotary positions from plain tensor ops; pairs are `(i, i + half)`, as in
/// candle's fused `rotary_emb::rope`. That kernel has no backward pass, so with
/// it queries and keys never trained (attention stayed at its random start).
/// `cos` and `sin` are `(time, half)` or, per stream, `(batch, time, half)`.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let (cos, sin) = match cos.rank() {
        2 => (
            cos.unsqueeze(0)?.unsqueeze(0)?,
            sin.unsqueeze(0)?.unsqueeze(0)?,
        ),
        _ => (cos.unsqueeze(1)?, sin.unsqueeze(1)?),
    };
    let a = x.narrow(D::Minus1, 0, half)?;
    let b = x.narrow(D::Minus1, half, half)?;
    let rotated_a = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?;
    let rotated_b = (a.broadcast_mul(&sin)? + b.broadcast_mul(&cos)?)?;
    Ok(Tensor::cat(&[rotated_a, rotated_b], D::Minus1)?)
}

/// Rotation tables of the time heads from each token's song time,
/// `(batch, time, half)`.
fn time_tables(
    ticks: &[u64],
    batch: usize,
    half: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let periods = time_rope::periods(half);
    let mut cos = Vec::with_capacity(ticks.len() * half);
    let mut sin = Vec::with_capacity(ticks.len() * half);
    for &tick in ticks {
        for &period in &periods {
            let (s, c) = time_rope::angle(tick, period).sin_cos();
            sin.push(s);
            cos.push(c);
        }
    }
    let shape = (batch, ticks.len() / batch, half);
    Ok((
        Tensor::from_vec(cos, shape, device)?,
        Tensor::from_vec(sin, shape, device)?,
    ))
}

fn linear(input: usize, output: usize, stdev: f64, vb: VarBuilder) -> Result<Linear> {
    let weight = vb.get_with_hints((output, input), "weight", Init::Randn { mean: 0.0, stdev })?;
    Ok(Linear::new(weight, None))
}

struct Block {
    ln1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ln2: LayerNorm,
    fc: Linear,
    out: Linear,
    /// Per-channel Snake frequencies when the activation is Snake.
    snake_alpha: Option<Tensor>,
}

impl Block {
    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.fc.forward(x)?;
        let h = match &self.snake_alpha {
            None => h.gelu()?,
            // x + sin²(a·x) / a
            Some(alpha) => {
                let periodic = h.broadcast_mul(alpha)?.sin()?.sqr()?;
                (&h + periodic.broadcast_div(&(alpha + 1e-9)?)?)?
            }
        };
        Ok(self.out.forward(&h)?)
    }
}

/// Cached keys and values of one layer: `(batch, heads, time, head_dim)`.
type LayerCache = Option<(Tensor, Tensor)>;

pub struct CandleGpt {
    config: ModelConfig,
    varmap: VarMap,
    device: Device,
    wte: Tensor,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    /// Projects phase features into the embedding when enabled.
    phase: Option<Linear>,
    /// Song time while streaming (phase features and time heads need it).
    codec: Box<dyn Codec>,
    ticks: TickTracker,
    cos: Tensor,
    sin: Tensor,
    cache: Vec<LayerCache>,
    /// Absolute position of the next token in the cached stream.
    position: usize,
    /// Last `num_tokens` tokens and their ticks, to rebuild the cache when
    /// positions run out.
    history: Vec<usize>,
    tick_history: Vec<u64>,
}

impl CandleGpt {
    /// A freshly initialised model.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        Self::new_on(config, &Device::Cpu)
    }

    pub fn new_on(config: &ModelConfig, device: &Device) -> Result<Self> {
        let mut config = config.clone();
        config.core = Core::Candle;
        config.validate()?;
        ensure!(
            config.head_size.is_multiple_of(2),
            "head_size must be even for RoPE"
        );
        let device = device.clone();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let embed = config.embedding_degree;
        let inner = config.num_heads * config.head_size;

        let wte = vb.get_with_hints(
            (config.vocab_size, embed),
            "wte",
            Init::Randn {
                mean: 0.0,
                stdev: INIT_STD,
            },
        )?;
        let residual_std = INIT_STD / (2.0 * config.num_layers as f64).sqrt();
        let blocks = (0..config.num_layers)
            .map(|layer| {
                let vb = vb.pp(format!("h{layer}"));
                Ok(Block {
                    ln1: LayerNorm::new(embed, vb.pp("ln1"))?,
                    qkv: linear(embed, 3 * inner, INIT_STD, vb.pp("qkv"))?,
                    proj: linear(inner, embed, residual_std, vb.pp("proj"))?,
                    ln2: LayerNorm::new(embed, vb.pp("ln2"))?,
                    fc: linear(embed, 4 * embed, INIT_STD, vb.pp("fc"))?,
                    out: linear(4 * embed, embed, residual_std, vb.pp("out"))?,
                    snake_alpha: match config.activation {
                        super::Activation::Gelu => None,
                        super::Activation::Snake => {
                            Some(vb.get_with_hints(4 * embed, "snake_alpha", Init::Const(1.0))?)
                        }
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ln_f = LayerNorm::new(embed, vb.pp("ln_f"))?;
        let phase = if config.phase_features {
            Some(linear(
                2 * PHASE_PERIODS.len(),
                embed,
                INIT_STD,
                vb.pp("phase"),
            )?)
        } else {
            None
        };
        ensure!(
            config.time_heads <= config.num_heads,
            "time heads ({}) can't exceed heads ({})",
            config.time_heads,
            config.num_heads
        );
        let codec = config.codec()?;
        let ticks = TickTracker::new(config.codec()?);
        let (cos, sin) = rope_tables(config.head_size, &device)?;

        Ok(Self {
            cache: vec![None; config.num_layers],
            config,
            varmap,
            device,
            wte,
            blocks,
            ln_f,
            phase,
            codec,
            ticks,
            cos,
            sin,
            position: 0,
            history: Vec::new(),
            tick_history: Vec::new(),
        })
    }

    /// Load weights saved by [`CandleGpt::save`].
    pub fn load(checkpoint: &Path) -> Result<Self> {
        Self::load_on(checkpoint, &Device::Cpu)
    }

    pub fn load_on(checkpoint: &Path, device: &Device) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        ensure!(
            config.core == Core::Candle,
            "{} is not a candle checkpoint",
            checkpoint.display()
        );
        let mut model = Self::new_on(&config, device)?;
        model
            .varmap
            .load(checkpoint)
            .with_context(|| format!("loading {}", checkpoint.display()))?;
        Ok(model)
    }

    pub fn save(&self, checkpoint: &Path) -> Result<()> {
        if let Some(parent) = checkpoint.parent() {
            fs::create_dir_all(parent)?;
        }
        self.varmap.save(checkpoint)?;
        fs::write(
            config_path(checkpoint),
            serde_json::to_string_pretty(&self.config)?,
        )?;
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|var| var.elem_count())
            .sum()
    }

    /// Logits `(batch, time, vocab)` for token IDs `(batch, time)` starting at
    /// absolute position `start`. With `use_cache`, keys and values are read
    /// from and appended to the cache.
    fn forward(
        &mut self,
        ids: &Tensor,
        ticks: &[u64],
        start: usize,
        use_cache: bool,
    ) -> Result<Tensor> {
        let (batch, time) = ids.dims2()?;
        let embed = self.config.embedding_degree;
        let heads = self.config.num_heads;
        let head = self.config.head_size;
        let context = self.config.num_tokens;
        let scale = 1.0 / (head as f64).sqrt();

        let cos = self.cos.narrow(0, start, time)?;
        let sin = self.sin.narrow(0, start, time)?;
        let time_heads = self.config.time_heads;
        let tables = if time_heads > 0 {
            ensure!(
                ticks.len() == batch * time,
                "time heads need a tick per token"
            );
            Some(time_tables(ticks, batch, head / 2, &self.device)?)
        } else {
            None
        };
        // Time heads first, rotated by song time; the rest by position.
        let rotate = |x: Tensor| -> Result<Tensor> {
            match &tables {
                None => rope(&x, &cos, &sin),
                Some(_) if time_heads == heads => {
                    let (tc, ts) = tables.as_ref().unwrap();
                    rope(&x, tc, ts)
                }
                Some((tc, ts)) => Ok(Tensor::cat(
                    &[
                        rope(&x.narrow(1, 0, time_heads)?, tc, ts)?,
                        rope(&x.narrow(1, time_heads, heads - time_heads)?, &cos, &sin)?,
                    ],
                    1,
                )?),
            }
        };
        // A causal mask is only needed when several new tokens attend to each
        // other, which only happens with an empty cache.
        let mask = if time > 1 {
            Some(causal_mask(time, &self.device)?)
        } else {
            None
        };

        let mut x = self
            .wte
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((batch, time, embed))?;
        if let Some(phase) = &self.phase {
            ensure!(
                ticks.len() == batch * time,
                "phase features need a tick per token"
            );
            x = (x + phase.forward(&phase_tensor(ticks, batch, &self.device)?)?)?;
        }
        for (layer, block) in self.blocks.iter().enumerate() {
            let h = block.ln1.forward(&x)?;
            let qkv = block.qkv.forward(&h)?;
            let split = |index: usize| -> Result<Tensor> {
                Ok(qkv
                    .narrow(2, index * heads * head, heads * head)?
                    .reshape((batch, time, heads, head))?
                    .transpose(1, 2)?
                    .contiguous()?)
            };
            let q = rotate(split(0)?)?;
            let mut k = rotate(split(1)?)?;
            let mut v = split(2)?;
            if use_cache {
                if let Some((past_k, past_v)) = &self.cache[layer] {
                    k = Tensor::cat(&[past_k, &k], 2)?;
                    v = Tensor::cat(&[past_v, &v], 2)?;
                }
                let keys = k.dim(2)?;
                if keys > context {
                    k = k.narrow(2, keys - context, context)?;
                    v = v.narrow(2, keys - context, context)?;
                }
                self.cache[layer] = Some((k.clone(), v.clone()));
            }
            let mut att = (q.matmul(&k.t()?.contiguous()?)? * scale)?;
            if let Some(mask) = &mask {
                att = att.broadcast_add(mask)?;
            }
            let att = softmax(&att, D::Minus1)?;
            let y = att
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((batch, time, heads * head))?;
            x = (x + block.proj.forward(&y)?)?;
            let h = block.ln2.forward(&x)?;
            x = (&x + block.mlp(&h)?)?;
        }
        let x = self.ln_f.forward(&x)?;
        Ok(x.broadcast_matmul(&self.wte.t()?)?)
    }

    fn last_logits(logits: &Tensor) -> Result<Vec<f32>> {
        let time = logits.dim(1)?;
        Ok(logits.narrow(1, time - 1, 1)?.flatten_all()?.to_vec1()?)
    }

    fn ids(&self, tokens: &[usize], batch: usize) -> Result<Tensor> {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        Ok(Tensor::from_vec(
            ids,
            (batch, tokens.len() / batch),
            &self.device,
        )?)
    }

    /// Mean cross-entropy of next-token prediction over a batch of windows.
    fn loss(
        &mut self,
        inputs: &[usize],
        ticks: &[u64],
        targets: &[usize],
        batch: usize,
    ) -> Result<Tensor> {
        let ids = self.ids(inputs, batch)?;
        let logits = self.forward(&ids, ticks, 0, false)?;
        let vocab = self.config.vocab_size;
        let targets = self.ids(targets, batch)?.flatten_all()?;
        Ok(cross_entropy(&logits.reshape(((), vocab))?, &targets)?)
    }
}

impl LanguageModel for CandleGpt {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        let context = self.config.num_tokens;
        // Ticks from the whole sequence, so the window keeps its song time.
        let ticks = token_ticks(self.codec.as_ref(), tokens.iter().copied());
        let start = tokens.len().saturating_sub(context);
        let ids = self.ids(&tokens[start..], 1)?;
        let logits = self.forward(&ids, &ticks[start..], 0, false)?;
        Self::last_logits(&logits)
    }
}

impl IncrementalModel for CandleGpt {
    fn reset(&mut self) {
        self.cache.iter_mut().for_each(|layer| *layer = None);
        self.position = 0;
        self.history.clear();
        self.tick_history.clear();
        self.ticks.reset();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        let context = self.config.num_tokens;
        if self.position >= MAX_POSITIONS {
            // Out of rotary positions: rebuild the cache from the last window.
            let history = std::mem::take(&mut self.history);
            let tick_history = std::mem::take(&mut self.tick_history);
            self.cache.iter_mut().for_each(|layer| *layer = None);
            self.position = 0;
            if !history.is_empty() {
                let ids = self.ids(&history, 1)?;
                self.forward(&ids, &tick_history, 0, true)?;
                self.position = history.len();
                self.history = history;
                self.tick_history = tick_history;
            }
        }
        let tick = self.ticks.push(token);
        let ids = self.ids(&[token], 1)?;
        let logits = self.forward(&ids, &[tick], self.position, true)?;
        self.position += 1;
        self.history.push(token);
        self.tick_history.push(tick);
        if self.history.len() > context {
            self.history.remove(0);
            self.tick_history.remove(0);
        }
        Self::last_logits(&logits)
    }
}

fn rope_tables(head: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let half = head / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / ROPE_BASE.powf(2.0 * i as f32 / head as f32))
        .collect();
    let mut angles = Vec::with_capacity(MAX_POSITIONS * half);
    for position in 0..MAX_POSITIONS {
        angles.extend(inv.iter().map(|f| position as f32 * f));
    }
    let angles = Tensor::from_vec(angles, (MAX_POSITIONS, half), device)?;
    Ok((angles.cos()?, angles.sin()?))
}

fn causal_mask(time: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..time)
        .flat_map(|row| (0..time).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    Ok(Tensor::from_vec(mask, (time, time), device)?)
}

impl CandleTrainable for CandleGpt {
    fn create(config: &ModelConfig, device: &Device) -> Result<Self> {
        Self::new_on(config, device)
    }

    fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        CandleGpt::load_on(checkpoint, device)
    }

    fn save(&self, checkpoint: &Path) -> Result<()> {
        CandleGpt::save(self, checkpoint)
    }

    fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    fn vars(&self) -> Vec<candle_core::Var> {
        self.varmap.all_vars()
    }

    fn loss(
        &mut self,
        inputs: &[usize],
        ticks: &[u64],
        targets: &[usize],
        batch: usize,
    ) -> Result<Tensor> {
        CandleGpt::loss(self, inputs, ticks, targets, batch)
    }
}

/// Train (or resume) the transformer; see [`candle_train::train`].
pub fn train(config: &ModelConfig, options: &TrainOptions) -> Result<()> {
    candle_train::train::<CandleGpt>(config, options)
}

/// Held-out loss of a transformer checkpoint.
pub fn evaluate_loss(options: &EvaluateOptions) -> Result<()> {
    candle_train::evaluate_loss::<CandleGpt>(options)
}

#[cfg(test)]
mod tests {
    use super::candle_train::sample_windows;
    use super::*;
    use crate::codec::CodecSpec;
    use candle_nn::{AdamW, Optimizer, ParamsAdamW};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn tiny() -> ModelConfig {
        ModelConfig {
            embedding_degree: 16,
            num_tokens: 12,
            num_layers: 2,
            num_heads: 2,
            head_size: 8,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        }
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn cache_matches_full_recompute() {
        let mut model = CandleGpt::new(&tiny()).unwrap();
        let tokens = [0, 5, 9, 140, 3, 17, 42, 42, 7];
        for end in 1..=tokens.len() {
            let full = model.next_logits(&tokens[..end]).unwrap();
            model.reset();
            let mut step = Vec::new();
            for &t in &tokens[..end] {
                step = model.push(t).unwrap();
            }
            assert!(close(&full, &step), "mismatch after {end} tokens");
        }
    }

    #[test]
    fn rope_matches_candles_kernel_for_shared_and_per_stream_tables() {
        let device = Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (2, 3, 5, 8), &device).unwrap();
        let (cos, sin) = rope_tables(8, &device).unwrap();
        let (cos, sin) = (cos.narrow(0, 7, 5).unwrap(), sin.narrow(0, 7, 5).unwrap());
        let ours = rope(&x, &cos, &sin)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let theirs = candle_nn::rotary_emb::rope(&x, &cos, &sin)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(close(&ours, &theirs));
        let (tc, ts) =
            time_tables(&[0, 24, 96, 384, 400, 3, 9, 27, 81, 243], 2, 4, &device).unwrap();
        let ours = rope(&x, &tc, &ts)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let theirs = candle_nn::rotary_emb::rope(&x, &tc, &ts)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(close(&ours, &theirs));
    }

    /// Queries and keys only train if gradients pass through the rotation.
    #[test]
    fn every_part_of_attention_gets_a_gradient() {
        for time_heads in [0, 1] {
            let config = ModelConfig {
                time_heads,
                ..tiny()
            };
            let mut model = CandleGpt::new(&config).unwrap();
            let tokens: Vec<u16> = [0, 10, 132, 150, 3, 145, 20, 133, 150].repeat(4);
            let ticks = token_ticks(model.codec.as_ref(), tokens.iter().map(|&t| t as usize));
            let mut rng = StdRng::seed_from_u64(3);
            let (x, t, y) = sample_windows(&tokens, &ticks, 2, config.num_tokens, &mut rng);
            let loss = model.loss(&x, &t, &y, 2).unwrap();
            let grads = loss.backward().unwrap();
            let inner = config.num_heads * config.head_size;
            let data = model.varmap.data().lock().unwrap();
            for layer in 0..config.num_layers {
                let weight = data.get(&format!("h{layer}.qkv.weight")).unwrap();
                let grad = grads.get(weight.as_tensor()).expect("qkv has a gradient");
                for (part, name) in ["query", "key", "value"].iter().enumerate() {
                    let size = grad
                        .narrow(0, part * inner, inner)
                        .unwrap()
                        .abs()
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap();
                    assert!(size > 1e-6, "layer {layer} {name}: gradient {size}");
                }
            }
        }
    }

    #[test]
    fn time_heads_cache_matches_full_recompute() {
        let config = ModelConfig {
            time_heads: 1,
            ..tiny()
        };
        let mut model = CandleGpt::new(&config).unwrap();
        let tokens = [0, 10, 132, 150, 3, 145, 20, 133, 150, 10];
        for end in 1..=tokens.len() {
            let full = model.next_logits(&tokens[..end]).unwrap();
            model.reset();
            let mut step = Vec::new();
            for &t in &tokens[..end] {
                step = model.push(t).unwrap();
            }
            assert!(close(&full, &step), "mismatch after {end} tokens");
        }
    }

    #[test]
    fn cache_slides_past_the_context_and_rebuilds_at_the_position_limit() {
        // Past the context the cache keeps the last `num_tokens` keys. Deeper
        // layers' cached keys were computed when older tokens were still
        // visible, so this is sliding-window attention, close to but not
        // identical to recomputing the last window.
        let config = tiny();
        let mut model = CandleGpt::new(&config).unwrap();
        let tokens: Vec<usize> = (0..30).map(|i| (i * 7) % 160).collect();
        let mut step = Vec::new();
        for &t in &tokens {
            step = model.push(t).unwrap();
        }
        assert!(step.iter().all(|x| x.is_finite()));
        let keys = model.cache[0].as_ref().unwrap().0.dim(2).unwrap();
        assert_eq!(keys, config.num_tokens);
        assert_eq!(model.history.len(), config.num_tokens);

        // Running out of rotary positions rebuilds the cache from history.
        model.position = MAX_POSITIONS;
        let rebuilt = model.push(5).unwrap();
        assert!(rebuilt.iter().all(|x| x.is_finite()));
        assert_eq!(model.position, config.num_tokens + 1);
    }

    #[test]
    fn learns_a_repeating_sequence_and_round_trips() {
        let config = tiny();
        let mut model = CandleGpt::new(&config).unwrap();
        let mut optimizer = AdamW::new(
            model.varmap.all_vars(),
            ParamsAdamW {
                lr: 0.01,
                ..ParamsAdamW::default()
            },
        )
        .unwrap();
        let pattern: Vec<u16> = [10, 20, 30, 40, 50].repeat(20);
        let mut rng = StdRng::seed_from_u64(1);
        let mut last = f32::MAX;
        for _ in 0..80 {
            let (x, t, y) = sample_windows(&pattern, &[], 4, config.num_tokens, &mut rng);
            let loss = model.loss(&x, &t, &y, 4).unwrap();
            optimizer.backward_step(&loss).unwrap();
            last = loss.to_scalar::<f32>().unwrap();
        }
        assert!(last < 0.5, "loss {last}");

        let dir = std::env::temp_dir().join(format!("sp-midi-candle-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        model.save(&path).unwrap();
        let mut loaded = CandleGpt::load(&path).unwrap();
        let prompt = [10, 20, 30];
        let a = model.next_logits(&prompt).unwrap();
        let b = loaded.next_logits(&prompt).unwrap();
        assert!(close(&a, &b));
        let best = b
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        assert_eq!(best, 40);
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn snake_trains_including_its_frequencies() {
        let config = ModelConfig {
            activation: super::super::Activation::Snake,
            ..tiny()
        };
        let mut model = CandleGpt::new(&config).unwrap();
        let alpha_before = model.blocks[0]
            .snake_alpha
            .as_ref()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let mut optimizer = AdamW::new(
            model.varmap.all_vars(),
            ParamsAdamW {
                lr: 0.01,
                ..ParamsAdamW::default()
            },
        )
        .unwrap();
        let pattern: Vec<u16> = [10, 20, 30, 40, 50].repeat(20);
        let mut rng = StdRng::seed_from_u64(1);
        let mut last = f32::MAX;
        for _ in 0..80 {
            let (x, t, y) = sample_windows(&pattern, &[], 4, config.num_tokens, &mut rng);
            let loss = model.loss(&x, &t, &y, 4).unwrap();
            optimizer.backward_step(&loss).unwrap();
            last = loss.to_scalar::<f32>().unwrap();
        }
        assert!(last < 0.5, "loss {last}");
        let alpha_after = model.blocks[0]
            .snake_alpha
            .as_ref()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            (alpha_after - alpha_before).abs() > 1e-3,
            "alpha did not train"
        );
    }

    #[test]
    fn phase_features_follow_song_time_and_stay_consistent_when_streaming() {
        use crate::codec::CodecSpec;
        let codec = CodecSpec::default().build().unwrap();
        let tokens = codec.parse("<BOS> N36 V6 D8 R D10 N38 V6 D10").unwrap();
        // After N36 V6 D8 the cursor is at 24 ticks; the rest adds 48.
        assert_eq!(
            token_ticks(codec.as_ref(), tokens.iter().copied()),
            vec![0, 0, 0, 24, 24, 72, 72, 72, 120]
        );

        let config = ModelConfig {
            phase_features: true,
            ..tiny()
        };
        let mut model = CandleGpt::new(&config).unwrap();
        let full = model.next_logits(&tokens).unwrap();
        model.reset();
        let mut step = Vec::new();
        for &t in &tokens {
            step = model.push(t).unwrap();
        }
        assert!(close(&full, &step));
        // A different song time changes the prediction.
        let shifted = codec
            .parse("<BOS> R D11 N36 V6 D8 R D10 N38 V6 D10")
            .unwrap();
        let other = model.next_logits(&shifted).unwrap();
        assert!(!close(&full, &other));
    }
}
