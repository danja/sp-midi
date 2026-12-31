use anyhow::Result;
use clap::{Parser, Subcommand};
use sp_midi::augment::Variant;
use sp_midi::codec::{CodecSpec, MetricSpec, PerformanceSpec, PositionStyle};
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::extract::{extract_manifest_with, validate_streams, ExtractOptions};
use sp_midi::generate::{generate, GenerateOptions};
use sp_midi::manifest::{
    read_paths, select_dev, split_validation, write_dev_manifest, write_inventory, SplitBy,
};
use sp_midi::midi::ChannelFilter;
use sp_midi::model::{LrSchedule, ModelConfig};
use sp_midi::nn::device::DeviceChoice;
use sp_midi::nn::{Activation, Core};
use sp_midi::parts::dataset::{prepare, PartsOptions};
use sp_midi::train::{evaluate_loss, train, EvaluateOptions, TrainOptions};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "sp-midi", version, about = "Lakh MIDI data preparation")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Walk the LMD directory tree and write a sorted MIDI file inventory.
    Inventory {
        #[arg(long, default_value = "data/lmd_full")]
        input: PathBuf,
        #[arg(long, default_value = "data/inventory.txt")]
        output: PathBuf,
    },
    /// Choose a deterministic dev subset from the inventory.
    SelectDev {
        #[arg(long, default_value = "data/inventory.txt")]
        inventory: PathBuf,
        #[arg(long, default_value = "data/dev-manifest.txt")]
        output: PathBuf,
        #[arg(long, default_value_t = 1000)]
        count: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Extract token streams from every file in a manifest.
    Extract {
        #[arg(long, default_value = "data/dev-manifest.txt")]
        manifest: PathBuf,
        #[arg(long, default_value = "data/dev/tokens")]
        output_dir: PathBuf,
        #[arg(long, default_value = "data/dev/errors.tsv")]
        errors: PathBuf,
        #[arg(long, default_value = "data/dev/summary.json")]
        summary: PathBuf,
        /// Keep all channels, only GM drums (channel 10), or everything but drums.
        #[arg(long, value_enum, default_value_t = ChannelFilter::All)]
        channels: ChannelFilter,
        /// Snap onsets to multiples of this many ticks at 96 PPQ (0 = off).
        #[arg(long, default_value_t = 0)]
        grid: u32,
        /// Skip tracks with fewer notes than this after filtering.
        #[arg(long, default_value_t = 1)]
        min_notes: usize,
        /// Write one stream per file with all kept tracks merged (for drum kits
        /// split over several tracks) instead of one per track.
        #[arg(long)]
        merge_tracks: bool,
        /// Lengthen notes held by the sustain pedal. Only useful with a codec
        /// whose notes can overlap (performance).
        #[arg(long)]
        sustain: bool,
        /// Copies to write of each track, as SEMITONES:PERCENT, e.g.
        /// `0:100,-3:95,4:105`. For training files, not held-out ones.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "0:100",
            allow_hyphen_values = true
        )]
        variants: Vec<Variant>,
        /// Token layout: `event` (v3 durations/rests), `metric` (bars and
        /// grid positions; drum kit classes when --channels drums) or
        /// `performance` (free timing and overlapping notes, for piano).
        #[arg(long, value_enum, default_value_t = CodecChoice::Event)]
        codec: CodecChoice,
        /// Metric codec grid resolution (must divide 96).
        #[arg(long, default_value_t = 12)]
        positions_per_quarter: u32,
        /// Metric codec position tokens: one per slot in the bar (flat), beat
        /// + slot when the beat changes (beat-sub), or every beat (beat-sub-dense).
        #[arg(long, value_enum, default_value_t = PositionStyle::BeatSubDense)]
        positions: PositionStyle,
    },
    /// Songs with a bass, chords and a melody, as streams where some parts are
    /// given and the others are to be predicted (docs/accompany.md).
    ExtractParts {
        #[arg(long, default_value = "data/full/inventory.txt")]
        manifest: PathBuf,
        /// Gets train-tokens, val-tokens and val/, which must not exist yet.
        #[arg(long, default_value = "data/parts")]
        output: PathBuf,
        /// Songs to keep after duplicates are gone; 0 for all.
        #[arg(long, default_value_t = 0)]
        max_songs: usize,
        /// Streams per training song, each in its own key with its own given
        /// parts and timing.
        #[arg(long, default_value_t = 3)]
        variants: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Musical metrics (density, grid share, polyphony, bar repetition) for
    /// token files or directories, e.g. training data vs generated samples.
    Metrics {
        /// `.tok` files or directories of them.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// `codec.json` or a checkpoint's `.json` to decode with (default:
        /// `codec.json` next to the inputs, else the event codec).
        #[arg(long)]
        codec: Option<PathBuf>,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Check that every token stream decodes without grammar errors.
    Validate {
        #[arg(long, default_value = "data/dev/tokens")]
        output_dir: PathBuf,
    },
    /// Split token streams into deterministic train/validation directories.
    SplitValidation {
        #[arg(long, default_value = "data/dev/tokens")]
        tokens_dir: PathBuf,
        #[arg(long, default_value = "data/dev/train-tokens")]
        train_dir: PathBuf,
        #[arg(long, default_value = "data/dev/val-tokens")]
        val_dir: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        val_fraction: f32,
        /// Assign each stream on its own, or keep all tracks of a song on one side.
        #[arg(long, value_enum, default_value_t = SplitBy::Stream)]
        split_by: SplitBy,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "data/dev/split.txt")]
        report: PathBuf,
    },
    /// Estimate sampled-window loss on held-out token streams.
    Evaluate {
        #[arg(long, default_value = "data/dev/model.safetensors")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "data/dev/val-tokens")]
        tokens_dir: PathBuf,
        #[arg(long, default_value_t = 200)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        /// Where to run the candle and lstm cores. cuda needs an NVIDIA card and
        /// a build with --features cuda.
        #[arg(long, value_enum, default_value_t = DeviceChoice::Cpu)]
        device: DeviceChoice,
    },
    /// Train or resume a model on the extracted token streams.
    Train {
        /// Model implementation: candle (transformer, the default), lstm, or
        /// femto (femtoGPT, the first one). An existing checkpoint keeps its own.
        /// candle and lstm checkpoints should end in .safetensors, femto in .bin.
        #[arg(long, value_enum)]
        core: Option<Core>,
        /// Feed-forward activation (snake needs --core candle).
        #[arg(long, value_enum, default_value_t = Activation::Gelu)]
        activation: Activation,
        /// Add sin/cos features of song time at beat and bar periods to each
        /// token (needs --core candle).
        #[arg(long)]
        phase: bool,
        /// Attention heads rotated by song time instead of token position
        /// (needs --core candle).
        #[arg(long, default_value_t = 0)]
        time_heads: usize,
        /// LSTM units per layer (--core lstm); 0 means 2 × --embedding.
        #[arg(long, default_value_t = 0)]
        hidden: usize,
        #[arg(long, default_value = "data/dev/tokens")]
        tokens_dir: PathBuf,
        #[arg(long, default_value = "data/dev/model.safetensors")]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 1000)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long)]
        max_streams: Option<usize>,
        #[arg(long, default_value_t = 0)]
        shard_index: usize,
        #[arg(long, default_value_t = 1)]
        shard_count: usize,
        #[arg(long, default_value_t = 64)]
        sample_tokens: usize,
        #[arg(long, default_value_t = 0.95)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.92)]
        top_p: f32,
        #[arg(long, default_value_t = 1.08)]
        repetition_penalty: f32,
        /// Save every this many steps (default 500). For femto it counts tens of
        /// steps (default 1).
        #[arg(long)]
        checkpoint_every: Option<usize>,
        /// Also keep each saved checkpoint as checkpoint-step-N.safetensors.
        /// femto always does.
        #[arg(long)]
        keep_checkpoints: bool,
        /// Print a sample every this many tens of steps (femto only).
        #[arg(long, default_value_t = 5)]
        sample_every: usize,
        #[arg(long, default_value_t = 64)]
        context: usize,
        #[arg(long, default_value_t = 64)]
        embedding: usize,
        #[arg(long, default_value_t = 4)]
        layers: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 0.0)]
        dropout: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.001)]
        lr_base: f32,
        #[arg(long, default_value_t = 0.00001)]
        lr_min: f32,
        #[arg(long, default_value_t = 100)]
        warmup: usize,
        #[arg(long, default_value_t = 50_000)]
        decay: usize,
        /// Where to run the candle and lstm cores. cuda needs an NVIDIA card and
        /// a build with --features cuda.
        #[arg(long, value_enum, default_value_t = DeviceChoice::Cpu)]
        device: DeviceChoice,
    },
    /// Generate a token stream and MIDI file from a trained checkpoint.
    Generate {
        #[arg(long, default_value = "data/dev/model.safetensors")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "<BOS>")]
        prompt: String,
        #[arg(long, default_value_t = 100)]
        count: usize,
        #[arg(long, default_value_t = 0.95)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.92)]
        top_p: f32,
        #[arg(long, default_value_t = 1.08)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "data/dev/sample.tok")]
        output: PathBuf,
        /// Make the model play more often (up to 1) or less often (down to -1);
        /// 0 is off. Event format.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        density: f32,
        /// How density works: cap (note/rest length limit, recommended), tilt
        /// (soft bias towards short lengths), or both.
        #[arg(long, value_enum, default_value_t = DensityMode::Cap)]
        density_mode: DensityMode,
        /// MIDI channel 1..=16 for the rendered .mid (use 10 for drums).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=16))]
        channel: u8,
    },
    /// Export a checkpoint as a small inference-only file for embedding.
    StripCheckpoint {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inventory { input, output } => {
            let count = write_inventory(&input, &output)?;
            println!(" Inventoried {count} MIDI files into {}", output.display());
        }
        Command::SelectDev {
            inventory,
            output,
            count,
            seed,
        } => {
            let paths = read_paths(&inventory)?;
            let selected = select_dev(&paths, count, seed);
            write_dev_manifest(&selected, &inventory, seed, &output)?;
            println!(
                "Selected {} of {} files (seed {seed}) into {}",
                selected.len(),
                paths.len(),
                output.display()
            );
        }
        Command::Extract {
            manifest,
            output_dir,
            errors,
            summary,
            channels,
            grid,
            min_notes,
            merge_tracks,
            sustain,
            variants,
            codec,
            positions_per_quarter,
            positions,
        } => {
            let drums = channels == ChannelFilter::Drums;
            let codec = match codec {
                CodecChoice::Event => CodecSpec::Event {
                    drum_lengths: drums,
                },
                CodecChoice::Metric => {
                    let mut spec = if drums {
                        MetricSpec::drums()
                    } else {
                        MetricSpec::melodic()
                    };
                    spec.positions_per_quarter = positions_per_quarter;
                    spec.positions = positions;
                    CodecSpec::Metric(spec)
                }
                CodecChoice::Performance => CodecSpec::Performance(PerformanceSpec::piano()),
            };
            let options = ExtractOptions {
                channels,
                grid,
                min_notes,
                merge_tracks,
                sustain,
                variants,
                codec,
            };
            let result =
                extract_manifest_with(&manifest, &output_dir, &errors, &summary, &options)?;
            println!("Extracted {result:?}");
            println!("Token streams: {}", output_dir.display());
            println!("Errors: {}", errors.display());
            println!("Summary: {}", summary.display());
        }
        Command::ExtractParts {
            manifest,
            output,
            max_songs,
            variants,
            seed,
        } => {
            let options = PartsOptions {
                max_songs,
                variants,
                seed,
                ..PartsOptions::default()
            };
            println!("{:#?}", prepare(&manifest, &output, &options)?);
        }
        Command::Validate { output_dir } => {
            let (files, notes) = validate_streams(&output_dir)?;
            println!("Validated {files} streams containing {notes} notes");
        }
        Command::SplitValidation {
            tokens_dir,
            train_dir,
            val_dir,
            val_fraction,
            split_by,
            seed,
            report,
        } => {
            let (train, val) = split_validation(
                &tokens_dir,
                &train_dir,
                &val_dir,
                val_fraction,
                split_by,
                seed,
                &report,
            )?;
            println!(
                "Split {} streams into {train} train and {val} validation (seed {seed})",
                train + val
            );
            println!("Report: {}", report.display());
        }
        Command::Evaluate {
            checkpoint,
            tokens_dir,
            steps,
            batch_size,
            device,
        } => {
            let options = EvaluateOptions {
                checkpoint,
                tokens_dir,
                steps,
                batch_size,
                device,
            };
            match sp_midi::nn::read_config(&options.checkpoint)?.core {
                Core::Femto if options.device != DeviceChoice::Cpu => {
                    anyhow::bail!("--device cuda needs a candle or lstm checkpoint")
                }
                Core::Femto => evaluate_loss(&options)?,
                #[cfg(feature = "candle")]
                Core::Candle => sp_midi::nn::candle::evaluate_loss(&options)?,
                #[cfg(feature = "candle")]
                Core::Lstm => sp_midi::nn::lstm::evaluate_loss(&options)?,
                #[cfg(not(feature = "candle"))]
                Core::Candle | Core::Lstm => {
                    anyhow::bail!("this build has no candle core; rebuild with default features (`cargo build --release`)")
                }
            }
        }
        Command::Train {
            core,
            activation,
            phase,
            time_heads,
            hidden,
            tokens_dir,
            checkpoint,
            steps,
            batch_size,
            max_streams,
            shard_index,
            shard_count,
            sample_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            checkpoint_every,
            keep_checkpoints,
            sample_every,
            context,
            embedding,
            layers,
            heads,
            dropout,
            seed,
            lr_base,
            lr_min,
            warmup,
            decay,
            device,
        } => {
            let core = sp_midi::nn::training_core(core, &checkpoint)?;
            let config = ModelConfig {
                ..ModelConfig::for_codec(CodecSpec::for_tokens_dir(&tokens_dir)?)?
            };
            let config = ModelConfig {
                num_tokens: context,
                embedding_degree: embedding,
                num_layers: layers,
                num_heads: heads,
                head_size: embedding / heads.max(1),
                dropout,
                seed,
                core,
                activation,
                phase_features: phase,
                time_heads,
                hidden_size: hidden,
                ..config
            };
            let schedule = LrSchedule {
                base: lr_base,
                minimum: lr_min,
                warmup_steps: warmup,
                decay_steps: decay,
            };
            let options = TrainOptions {
                steps,
                batch_size,
                max_streams,
                shard: sp_midi::train::ShardOptions {
                    index: shard_index,
                    count: shard_count,
                },
                tokens_dir,
                checkpoint,
                sample_tokens,
                sampling: sp_midi::runtime::SamplingOptions {
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                },
                checkpoint_every: checkpoint_every.unwrap_or(match core {
                    Core::Femto => 1,
                    Core::Candle | Core::Lstm => 500,
                }),
                keep_checkpoints,
                sample_every,
                schedule,
                device,
            };
            match core {
                Core::Femto if options.device != DeviceChoice::Cpu => {
                    anyhow::bail!("--device cuda needs --core candle or lstm")
                }
                Core::Femto => train(&config, &options)?,
                #[cfg(feature = "candle")]
                Core::Candle => sp_midi::nn::candle::train(&config, &options)?,
                #[cfg(feature = "candle")]
                Core::Lstm => sp_midi::nn::lstm::train(&config, &options)?,
                #[cfg(not(feature = "candle"))]
                Core::Candle | Core::Lstm => {
                    anyhow::bail!("this build has no candle core; rebuild with default features (`cargo build --release`), or use --core femto")
                }
            }
        }
        Command::Metrics {
            inputs,
            codec,
            json,
        } => {
            let spec = sp_midi::metrics::codec_for(&inputs, codec.as_deref())?;
            let codec = spec.build()?;
            let files = sp_midi::metrics::token_files(&inputs)?;
            let streams = sp_midi::metrics::load_streams(codec.as_ref(), &files)?;
            let metrics = sp_midi::metrics::compute(&streams);
            if json {
                println!("{}", serde_json::to_string_pretty(&metrics)?);
            } else {
                println!("streams        {}", metrics.streams);
                println!("notes          {}", metrics.notes);
                println!("notes/bar      {:.2}", metrics.notes_per_bar);
                println!("notes/act. bar {:.2}", metrics.notes_per_active_bar);
                println!("empty bars     {:.3}", metrics.empty_bar_share);
                println!("on 16th grid   {:.3}", metrics.grid16_share);
                println!("polyphony      {:.2}", metrics.polyphony);
                println!("repeat lag 1   {:.3}", metrics.repeat_1);
                println!("repeat lag 4   {:.3}", metrics.repeat_4);
                let top: Vec<String> = metrics
                    .top_pitches
                    .iter()
                    .map(|(pitch, share)| format!("{pitch}:{share:.2}"))
                    .collect();
                println!("top pitches    {}", top.join(" "));
            }
        }
        Command::Generate {
            checkpoint,
            prompt,
            count,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seed,
            output,
            channel,
            density,
            density_mode,
        } => {
            let options = GenerateOptions {
                checkpoint,
                prompt,
                count,
                sampling: sp_midi::runtime::SamplingOptions {
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                },
                seed,
                output,
                channel: channel - 1,
                shaping: DensityShaping::new(density, density_mode),
            };
            generate(&options)?;
        }
        Command::StripCheckpoint { input, output } => {
            sp_midi::runtime::write_inference_checkpoint(&input, &output)?;
            println!(
                "Wrote inference checkpoint {} and config {}",
                output.display(),
                output.with_extension("json").display()
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CodecChoice {
    Event,
    Metric,
    Performance,
}
