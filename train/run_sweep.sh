#!/bin/bash
# Run the whole stage-2 sweep, one experiment after another.
#   cd LilyCascade && source .venv/bin/activate && bash train/run_sweep.sh
# Each run saves to runs/experiments/<name>/ and its console output to
# runs/experiments/logs/<name>.log. A run whose folder already exists is
# skipped, so you can stop (Ctrl+C) and start this script again safely.
# At the end it builds the before/after table in runs/comparisons/.

EPOCHS=300
STACK="--box-jitter 0.15 --yolo-train-boxes --augment strong"   # e02-e04 combined

run() {   # run <name> <flags...>
  name=$1; shift
  if [ -d "runs/experiments/$name" ]; then echo "skip $name (already exists)"; return; fi
  echo "=== $name: $* ($(date +%H:%M))"
  python train/experiment_tips.py --name "$name" --epochs $EPOCHS "$@" \
    2>&1 | tee "runs/experiments/logs/$name.log" | grep -E "^epoch|^best|Early|Error"
}
mkdir -p runs/experiments/logs

# Each step adds ONE change to the step before, so each gain can be credited.
run e01_control                                                  # old recipe, new pipeline
run e02_jitter      --box-jitter 0.15                            # + imperfect boxes
run e03_yoloboxes   --box-jitter 0.15 --yolo-train-boxes         # + YOLO's real boxes
run e04_strongaug   $STACK                                       # + colour/blur/noise
# Proposal hyperparameters, each tried on top of e04:
run e05_sigma3      $STACK --sigma 3                             # wider Gaussian
run e06_crop320     $STACK --crop-size 320                       # bigger crops
run e07_cosine      $STACK --schedule cosine --lr 2e-3           # LR schedule

python evaluate/compare_models.py --models runs/experiments/e0*/best.pt
