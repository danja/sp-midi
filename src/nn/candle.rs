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

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{
    loss::cross_entropy, ops::softmax, rotary_emb::rope, AdamW, Init, Linear, Optimizer,
    ParamsAdamW, VarBuilder, VarMap,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::Instant;

use super::{config_path, Core, IncrementalModel, LanguageModel};
use crate::model::{MidiTokenizer, ModelConfig};
use crate::train::{check_tokens_codec, load_dataset, EvaluateOptions, ShardOptions, TrainOptions};

/// Rotary tables cover this many positions; past it the cache is rebuilt
/// from the last window (rare: 16k tokens is several minutes of music).
const MAX_POSITIONS: usize = 1 << 14;
const ROPE_BASE: f32 = 10_000.0;
/// GPT-2 initialisation: weights ~ N(0, 0.02); projections back into the
/// residual stream are further scaled by 1/sqrt(2 * layers). candle's default
/// (Kaiming-uniform) linears start ~25x larger than the embeddings, which buries
/// token identity in the residual stream and slows learning several-fold.
const INIT_STD: f64 = 0.02;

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
    cos: Tensor,
    sin: Tensor,
    cache: Vec<LayerCache>,
    /// Absolute position of the next token in the cached stream.
    position: usize,
    /// Last `num_tokens` tokens, to rebuild the cache when positions run out.
    history: Vec<usize>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct TrainState {
    step: usize,
}

impl CandleGpt {
    /// A freshly initialised model.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        let mut config = config.clone();
        config.core = Core::Candle;
        config.validate()?;
        ensure!(
            config.head_size.is_multiple_of(2),
            "head_size must be even for RoPE"
        );
        let device = Device::Cpu;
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
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ln_f = LayerNorm::new(embed, vb.pp("ln_f"))?;
        let (cos, sin) = rope_tables(config.head_size, &device)?;

        Ok(Self {
            cache: vec![None; config.num_layers],
            config,
            varmap,
            device,
            wte,
            blocks,
            ln_f,
            cos,
            sin,
            position: 0,
            history: Vec::new(),
        })
    }

    /// Load weights saved by [`CandleGpt::save`].
    pub fn load(checkpoint: &Path) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        ensure!(
            config.core == Core::Candle,
            "{} is not a candle checkpoint",
            checkpoint.display()
        );
        let mut model = Self::new(&config)?;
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
    fn forward(&mut self, ids: &Tensor, start: usize, use_cache: bool) -> Result<Tensor> {
        let (batch, time) = ids.dims2()?;
        let embed = self.config.embedding_degree;
        let heads = self.config.num_heads;
        let head = self.config.head_size;
        let context = self.config.num_tokens;
        let scale = 1.0 / (head as f64).sqrt();

        let cos = self.cos.narrow(0, start, time)?;
        let sin = self.sin.narrow(0, start, time)?;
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
            let q = rope(&split(0)?, &cos, &sin)?;
            let mut k = rope(&split(1)?, &cos, &sin)?;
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
            x = (&x + block.out.forward(&block.fc.forward(&h)?.gelu()?)?)?;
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
    fn loss(&mut self, inputs: &[usize], targets: &[usize], batch: usize) -> Result<Tensor> {
        let ids = self.ids(inputs, batch)?;
        let logits = self.forward(&ids, 0, false)?;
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
        let window = &tokens[tokens.len().saturating_sub(context)..];
        let ids = self.ids(window, 1)?;
        let logits = self.forward(&ids, 0, false)?;
        Self::last_logits(&logits)
    }
}

impl IncrementalModel for CandleGpt {
    fn reset(&mut self) {
        self.cache.iter_mut().for_each(|layer| *layer = None);
        self.position = 0;
        self.history.clear();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        let context = self.config.num_tokens;
        if self.position >= MAX_POSITIONS {
            // Out of rotary positions: rebuild the cache from the last window.
            let history = std::mem::take(&mut self.history);
            self.reset();
            if !history.is_empty() {
                let ids = self.ids(&history, 1)?;
                self.forward(&ids, 0, true)?;
                self.position = history.len();
                self.history = history;
            }
        }
        let ids = self.ids(&[token], 1)?;
        let logits = self.forward(&ids, self.position, true)?;
        self.position += 1;
        self.history.push(token);
        if self.history.len() > context {
            self.history.remove(0);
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

/// Random windows of `context + 1` tokens (wrapping at the end), as femtoGPT
/// samples them.
fn sample_windows<R: Rng>(
    dataset: &[usize],
    batch: usize,
    context: usize,
    rng: &mut R,
) -> (Vec<usize>, Vec<usize>) {
    let mut inputs = Vec::with_capacity(batch * context);
    let mut targets = Vec::with_capacity(batch * context);
    for _ in 0..batch {
        let start = rng.gen_range(0..dataset.len());
        let window: Vec<usize> = dataset
            .iter()
            .cycle()
            .skip(start)
            .take(context + 1)
            .copied()
            .collect();
        inputs.extend(&window[..context]);
        targets.extend(&window[1..]);
    }
    (inputs, targets)
}

fn state_path(checkpoint: &Path) -> std::path::PathBuf {
    checkpoint.with_extension("train.json")
}

/// Train (or resume) a candle model. Prints `Step: N Loss: X` lines like the
/// femtoGPT trainer, so the scripts read both.
///
/// Resuming restores weights and the step count; AdamW moments start fresh.
pub fn train(config: &ModelConfig, options: &TrainOptions) -> Result<()> {
    if options.steps == 0 || options.batch_size == 0 {
        bail!("steps and batch_size must be positive");
    }
    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let tokenizer = MidiTokenizer::for_config(config)?;
    let (dataset, streams) = load_dataset(
        &options.tokens_dir,
        &tokenizer,
        options.max_streams,
        &options.shard,
    )?;
    ensure!(
        dataset.len() > config.num_tokens,
        "not enough tokens to train on"
    );

    let mut model = CandleGpt::new(config)?;
    let mut state = TrainState::default();
    if options.checkpoint.is_file() {
        let saved = super::read_config(&options.checkpoint)?;
        let mut wanted = model.config.clone();
        wanted.seed = saved.seed;
        if saved != wanted {
            bail!(
                "checkpoint {} has a different config; use a new path",
                options.checkpoint.display()
            );
        }
        model = CandleGpt::load(&options.checkpoint)?;
        if let Ok(text) = fs::read_to_string(state_path(&options.checkpoint)) {
            state = serde_json::from_str(&text)?;
        }
        println!(
            "Resuming {} at step {}",
            options.checkpoint.display(),
            state.step
        );
    }
    println!(
        "candle core: {} parameters, {} tokens from {} streams",
        model.parameter_count(),
        dataset.len(),
        streams
    );

    let mut optimizer = AdamW::new(
        model.varmap.all_vars(),
        ParamsAdamW {
            lr: f64::from(options.schedule.rate(state.step)),
            weight_decay: 0.01,
            ..ParamsAdamW::default()
        },
    )?;
    let mut rng = StdRng::seed_from_u64(config.seed ^ state.step as u64);
    let save = |model: &CandleGpt, state: &TrainState| -> Result<()> {
        model.save(&options.checkpoint)?;
        fs::write(
            state_path(&options.checkpoint),
            serde_json::to_string(state)?,
        )?;
        Ok(())
    };

    for _ in 0..options.steps {
        let started = Instant::now();
        optimizer.set_learning_rate(f64::from(options.schedule.rate(state.step)));
        let (inputs, targets) =
            sample_windows(&dataset, options.batch_size, config.num_tokens, &mut rng);
        let loss = model.loss(&inputs, &targets, options.batch_size)?;
        optimizer.backward_step(&loss)?;
        state.step += 1;
        println!(
            "Step: {} Loss: {} (Elapsed: {}ms)",
            state.step,
            loss.to_scalar::<f32>()?,
            started.elapsed().as_millis()
        );
        if state.step.is_multiple_of(options.checkpoint_every.max(1)) {
            save(&model, &state)?;
            println!("Saved checkpoint at optimizer step {}", state.step);
        }
    }
    save(&model, &state)?;
    println!("Saved final checkpoint to {}", options.checkpoint.display());
    Ok(())
}

/// Held-out loss over random windows, printed as `Step: N Loss: X` lines.
pub fn evaluate_loss(options: &EvaluateOptions) -> Result<()> {
    let mut model = CandleGpt::load(&options.checkpoint)?;
    let config = model.config.clone();
    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let tokenizer = MidiTokenizer::for_config(&config)?;
    let (dataset, _) = load_dataset(
        &options.tokens_dir,
        &tokenizer,
        None,
        &ShardOptions::default(),
    )?;
    let mut rng = StdRng::seed_from_u64(0xe7a1);
    for step in 1..=options.steps {
        let (inputs, targets) =
            sample_windows(&dataset, options.batch_size, config.num_tokens, &mut rng);
        let loss = model.loss(&inputs, &targets, options.batch_size)?;
        println!("Step: {step} Loss: {}", loss.to_scalar::<f32>()?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::CodecSpec;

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
        let pattern: Vec<usize> = [10, 20, 30, 40, 50].repeat(20);
        let mut rng = StdRng::seed_from_u64(1);
        let mut last = f32::MAX;
        for _ in 0..80 {
            let (x, y) = sample_windows(&pattern, 4, config.num_tokens, &mut rng);
            let loss = model.loss(&x, &y, 4).unwrap();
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
}
