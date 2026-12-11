# Sourced by the training scripts. Set D (data directory), STEPS, and CORE if it
# isn't lstm.
#
# `train --steps` counts steps from the checkpoint on, so `run` passes only
# what is left of STEPS, and rerunning a script resumes it.

# A copy, so that later builds don't touch running or resumed jobs.
prepare_binary() {
  cargo build --release --quiet
  [[ -x "$D/sp-midi-train" ]] || cp target/release/sp-midi "$D/sp-midi-train"
}

run() { # name seed extra-flags...
  local name=$1 seed=$2 done=0 state="$D/$1/model.train.json"
  shift 2
  [[ -f "$state" ]] && done=$(grep -o '[0-9]\+' "$state")
  if (( done >= STEPS )); then
    echo "$name already at $done steps"
    return
  fi
  RAYON_NUM_THREADS=1 nice -n 19 "$D/sp-midi-train" train --core "${CORE:-lstm}" "$@" \
    --seed "$seed" --tokens-dir "$D/train-tokens" --checkpoint "$D/$name/model.safetensors" \
    --steps $((STEPS - done)) --batch-size 8 --warmup 300 --decay "$STEPS" \
    --checkpoint-every 5000 >> "$D/$name.log" 2>&1 && echo "$name done" || echo "$name FAILED"
}
