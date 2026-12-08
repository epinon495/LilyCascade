#!/bin/bash
# Round 2: build on the round-1 winner (e05: jitter + YOLO boxes + strong aug + sigma 3)
# and check how much of the gain is luck (same settings, different random seeds).
#   bash train/run_sweep2.sh        (don't edit this file while it is running)
EPOCHS=300
BEST="--box-jitter 0.15 --yolo-train-boxes --augment strong --sigma 3"

run() {
  name=$1; shift
  if [ -d "runs/experiments/$name" ]; then echo "skip $name (already exists)"; return; fi
  echo "=== $name: $* ($(date +%H:%M))"
  python train/experiment_tips.py --name "$name" --epochs $EPOCHS "$@" \
    2>&1 | tee "runs/experiments/logs/$name.log" | grep -E "^epoch|^best|Early|Error"
}
mkdir -p runs/experiments/logs

run e08_camera     $BEST --augment camera     # + camera effects (low res, motion blur, blue shadow tint)
run e09_sigma4     $BEST --sigma 4            # does a wider Gaussian keep helping?
run e05_seed1      $BEST --seed 1             # same as e05, new seed -> run-to-run noise
run e05_seed2      $BEST --seed 2
run e01_seed1      --seed 1                   # control with a new seed, for a fair gap

python evaluate/compare_models.py --models runs/experiments/e0*/best.pt
