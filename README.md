# LilyCascade

Computer vision for the UA-Bee pollinator drone: find lilies, then find the
anther and stigma tips on each lily, fast enough to run on a Raspberry Pi 5
with an Arducam.

![Left: a photo with a box around one lily. Right: that lily up close with its anther and stigma tips marked.](docs/images/cascade_example.jpg)

*Output of the default models on a validation photo. Left: stage 1 boxes a lily
(the preview draws only the most confident one). Right: stage 2 marks anther
tips (yellow) and the stigma tip (blue).*

```
camera frame ──► Stage 1: YOLO26n ──► lily boxes ──► crop each lily to 256x256
                                                          │
          tips in frame pixels ◄── peaks ◄── Stage 2: TipUNet (2 heatmaps:
                                                anther tips, stigma tips)
```

**New here? Read [docs/GUIDE.md](docs/GUIDE.md)**, a plain-English tour of every part.

## Results

| What | Result | Data | Source |
|---|---|---|---|
| Lily detection (stage 1) | precision 0.84, recall 0.51 (27 of 53 lilies found, 5 extra boxes) | held-out test | `evaluate/compare_models.py --split test`, 2026-12-07 |
| Tip detection, default model (`tips_w16_256_calibrated_v1`) | anther P 0.58 / R 0.47 / F1 0.52; stigma P 0.60 / R 0.51 / F1 0.55 | held-out test, full cascade | same run |
| Tip detection, sweep winner (`e05_sigma3`, not yet the default) | anther P 0.67 / R 0.54 / F1 0.60; stigma P 0.90 / R 0.51 / F1 0.65 | held-out test, full cascade | same run |
| Tip detection, default model | anther P 0.74 / R 0.51 / F1 0.60; stigma P 0.90 / R 0.59 / F1 0.71 | validation, full cascade | `evaluate/evaluate_cascade.py`, 2026-12-06 |
| Frame rate on the Pi 5 | **10.4 FPS** with a lily in view, up from 4.8 before the speed-up | live camera, 1296 x 972, capped at 15 FPS | `pi/live_cascade.py`, 2026-12-06; settings in [pi/README.md](pi/README.md#making-it-faster-pi-timing-test) |

- **Held-out test:** 24 photos from scenes never used for training or tuning
  (53 lilies, 105 anther tips, 35 stigma tips). **Validation:** 21 photos, also
  used to choose epochs and thresholds, so those scores are optimistic.
- **Full cascade** means stage 2 runs on stage 1's boxes, at lily confidence
  0.60, so a missed lily costs all of its tips. A lily counts as found at
  IoU >= 0.5; a tip counts as found within 6 px of its label at crop scale.
- **Main weakness:** stage 1 misses lilies in new scenes, which limits the whole
  cascade. With hand-drawn lily boxes instead, `e05_sigma3` reaches F1 0.68 on
  anthers and 0.74 on stigmas (`--crop-mode labelled`, same test photos).
- **Frame rate** was measured with the default tip model in int8 ONNX, run on
  every 3rd frame, and stage 1 in NCNN on every frame. `e05_sigma3` has the same
  network size but has not been timed on the Pi.
- The scripts write these scores to `runs/`, which is not in git.
- `e05_sigma3` is one training run (seed 42). The mean F1 over three seeds is
  0.59 on anthers and 0.60 on stigmas.

## Who did what

- **Everett Pinon** chose the two-stage design, curated and hand-labeled the
  images in CVAT, trained and tuned the YOLO models, directed the experiments
  and deployed the system to the Pi.
- **A teammate** did the early model research and trade studies and took about
  450 flower photos.
- **AI coding agents** wrote much of the code under Everett's direction. Codex
  wrote the original training, evaluation and Pi scripts. Claude reorganized the
  code and wrote the experiment sweep, shared scoring, clustering, Pi speed-up
  and docs.

## Folders

| Folder | What is in it |
|---|---|
| `lilycascade/` | Shared code every script uses: settings, the tip network, cropping, scoring. |
| `data/` | Build the datasets from photos + CVAT labels (run in order 1, 2, 3). |
| `train/` | Train stage 1 (YOLO) and stage 2 (TipUNet). Configs in `train/configs/`. |
| `evaluate/` | Score the cascade, draw previews, YOLO threshold checks, crop clustering. |
| `pi/` | Everything that runs on the Raspberry Pi. See `pi/README.md`. |
| `tests/` | Fast checks with no photos needed: `python -m unittest discover -s tests` |
| `datasets/annotations/` | CVAT label XML files (tracked). Photos and crops are **not** in git. |
| `runs/` | Training and evaluation outputs (not in git). |

## Default models (set in `lilycascade/settings.py`)

| Stage | Run folder | Settings |
|---|---|---|
| 1. Lily detector | `runs/lily_n416_baseline` | YOLO26n, input 416, confidence 0.60 |
| 2. Tip network | `runs/tips_w16_256_calibrated_v1` | TipUNet width 16, epoch 242, anther 0.70, stigma 0.60 |

## Try it

The tests need no photos or weights, so they run from a fresh clone:

```sh
git clone https://github.com/epinon495/LilyCascade.git
cd LilyCascade
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
```

The commands below also need the photos and trained weights, which are not in
git (see [Data and weights](#data-and-weights)):

```sh
python evaluate/evaluate_cascade.py          # score the full cascade
python evaluate/preview_cascade.py           # draw predictions on one photo
python train/train_tips.py --config train/configs/tips_w16.json --run-dir runs/my_new_run
python pi/export_models.py                   # copy weights for the Pi
```

## Project 2 (MTH 4224): improving stage 2

Project 2 improves the second stage (the anther/stigma tip network) and makes
the whole cascade fast enough for the Pi 5. Where each part of the report
lives in the code:

| Report part | Script(s) | What it does |
|---|---|---|
| Tip-network training | `train/train_tips.py`, `lilycascade/tip_model.py`, `lilycascade/training.py` | The two-channel TipUNet (anther + stigma heatmaps) and its original training loop on fixed crops. |
| Hyperparameter sweep e01–e09 | `train/experiment_tips.py`, `train/run_sweep.sh` (round 1, e01–e07), `train/run_sweep2.sh` (round 2, e08, e09 and seed repeats) | Trains on crops cut fresh each epoch, so box jitter, YOLO boxes, augmentation, Gaussian sigma, crop size and LR schedule can each be switched on with a flag. Each run is scored end to end on the validation photos. Winner: e05 (jitter + YOLO boxes + strong augmentation + sigma 3). |
| End-to-end scoring | `lilycascade/end_to_end.py`, `evaluate/compare_models.py` | One scoring routine for every model: YOLO crops in, tips out, matched against the labelled tips. `compare_models.py` prints the before/after table. |
| Held-out test set | `data/cvat_boxes_to_yolo.py`, `evaluate/compare_models.py --split test` | Converts the CVAT lily boxes of the test photos to YOLO labels, then scores every model on test with thresholds picked on validation only. |
| Unsupervised learning (clustering) | `evaluate/cluster_crop_failures.py`, `evaluate/README_crop_clusters.md` | k-means on the tip network's bottleneck features (after PCA), then per-cluster precision/recall to find the kinds of crops the model fails on. |
| Pi speed-up | `pi/export_tip_model.py`, `pi/fast_tips.py` (`TipModelONNX`, `TipModelNCNN`, `TipScheduler`), `pi/benchmark_tips.py`, `pi/time_cascade.py`, `pi/live_cascade.py` | Exports the tip network to ONNX / int8 / NCNN, checks it gives the same tips as PyTorch, and runs it only every Nth frame (`--tip-every 3`). See `pi/README.md`. |

Run order for the sweep (from this folder, with `.venv` active):

```sh
bash train/run_sweep.sh                         # round 1: e01-e07
bash train/run_sweep2.sh                        # round 2: e08, e09, seed repeats
# final numbers on the test photos
python evaluate/compare_models.py --split test --models runs/experiments/e05_*/best.pt
# clustering analysis
python evaluate/cluster_crop_failures.py --dataset datasets/tip_crops_v2 \
    --run runs/tips_w16_256_calibrated_v1 --out runs/crop_clusters_v1
```

Note: `lilycascade/settings.py` still points the cascade and the Pi at the
pre-Project-2 tip model (`tips_w16_256_calibrated_v1`). The sweep winner
lives in `runs/experiments/e05_sigma3/`.

## Data and weights

Photos, crops, the test set and all trained weights
(`.pt`, `.onnx`, NCNN files) are kept out of git by `.gitignore`; only the CVAT
label XML files in `datasets/annotations/` are tracked. They are available on
request.
