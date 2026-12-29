# What to run now

Run from the repo root on branch `drums-vocab-v3`; each block pastes as-is.
Step times are from the 2-core cloud session; your PC is probably faster.
Background for every step is in `improve-plan.md` and `docs/`.

## 1. Update and build (~5 min first time)

```sh
git checkout drums-vocab-v3 && git pull
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --release
cargo build --release                      # includes the new candle core
```

## 2. Try the models in Reaper

```sh
INSTALL=1 scripts/build-plugin.sh
```

Put the plugin on a track with a drum kit (Part on Drums) and on another with a
synth (Part on Melodic, Voice Stack 1), and on a third with a piano (Part on Piano,
Voice Stack 1, Repetition Penalty 1.0). On each, compare Transformer with LSTM.
Things worth reporting: which sounds better, whether switching Part or Model
while playing ever hangs or leaves a note on, and whether closing and reopening
the editor is safe.

## 3. Resume training after a restart

Each of these carries on from its last checkpoint, and does nothing if it has
finished:

```sh
bash scripts/train-transformers.sh
bash scripts/train-melodic.sh
bash scripts/train-drums-full.sh
```

## 4. Put a trained model in the plugin and browser version

```sh
bash scripts/install-models.sh lstm=data/drums-full/lstm112-c64
```

The names are `lstm`, `transformer`, `melodic-lstm`, `melodic-transformer`,
`piano-lstm` and `piano-transformer`.
Then build again as in step 2.

## 5. Set up GPU training (optional)

Installs NVIDIA's CUDA toolkit into `~/cuda`, without touching the driver:

```sh
wget https://developer.download.nvidia.com/compute/cuda/13.4.3/local_installers/cuda_13.4.3_linux.run
echo "d79b49d3ab39f5d45d48d91b31275de4  cuda_13.4.3_linux.run" | md5sum -c
sh cuda_13.4.3_linux.run --nox11 --silent --toolkit --toolkitpath=$HOME/cuda --no-man-page
```

Then build, check and time it. Wait until the CPU training has finished, or the
CPU timings will be off:

```sh
export CUDA_HOME=$HOME/cuda PATH=$HOME/cuda/bin:$PATH LD_LIBRARY_PATH=$HOME/cuda/lib64
cargo test --release --features cuda --target-dir target/cuda
bash scripts/gpu-benchmark.sh
```
