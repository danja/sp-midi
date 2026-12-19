# Sourced by the training scripts. Set D (data directory), STEPS, and CORE if it
# isn't lstm. BATCH (default 8) is the batch size. DEVICE=cuda trains on the
# NVIDIA card, with a build that has the cuda feature (docs/training.md).
# RUNS limits a script to the runs named in it.
#
# `train --steps` counts steps from the checkpoint on, so `run` passes only
# what is left of STEPS, and rerunning a script resumes it.

# A copy, so that later builds don't touch running or resumed jobs.
# TRAIN_BINARY names the copy (default sp-midi-train or sp-midi-train-cuda in
# $D); give a new name when a fix must reach the next runs.
prepare_binary() {
  if [[ "${DEVICE:-cpu}" == cuda ]]; then
    cargo build --release --quiet --features cuda --target-dir target/cuda
    [[ -x "$D/${TRAIN_BINARY:-sp-midi-train-cuda}" ]] ||
      cp target/cuda/release/sp-midi "$D/${TRAIN_BINARY:-sp-midi-train-cuda}"
  else
    cargo build --release --quiet
    [[ -x "$D/${TRAIN_BINARY:-sp-midi-train}" ]] ||
      cp target/release/sp-midi "$D/${TRAIN_BINARY:-sp-midi-train}"
  fi
}

run() { # name seed extra-flags...
  local name=$1 seed=$2 done=0 state="$D/$1/model.train.json"
  shift 2
  # RUNS, if set, is a space-separated list of the run names to do.
  if [[ -n "${RUNS:-}" && " $RUNS " != *" $name "* ]]; then
    return
  fi
  [[ -f "$state" ]] && done=$(grep -o '[0-9]\+' "$state")
  if (( done >= STEPS )); then
    echo "$name already at $done steps"
    return
  fi
  local binary="$D/${TRAIN_BINARY:-sp-midi-train}"
  [[ "${DEVICE:-cpu}" == cuda ]] && binary="$D/${TRAIN_BINARY:-sp-midi-train-cuda}"
  RAYON_NUM_THREADS=1 nice -n 19 "$binary" train --core "${CORE:-lstm}" "$@" \
    --device "${DEVICE:-cpu}" \
    --seed "$seed" --tokens-dir "$D/train-tokens" --checkpoint "$D/$name/model.safetensors" \
    --steps $((STEPS - done)) --batch-size "${BATCH:-8}" --warmup 300 --decay "$STEPS" \
    --checkpoint-every 5000 >> "$D/$name.log" 2>&1 && echo "$name done" || echo "$name FAILED"
}
