# LilyCascade

Computer vision for the UA-Bee pollinator drone: find lilies, then find the
anther and stigma tips on each lily, fast enough to run on a Raspberry Pi 5
with an Arducam.

```
camera frame ──► Stage 1: YOLO26n ──► lily boxes ──► crop each lily to 256x256
                                                          │
          tips in frame pixels ◄── peaks ◄── Stage 2: TipUNet (2 heatmaps:
                                                anther tips, stigma tips)
```

**New here? Read [docs/GUIDE.md](docs/GUIDE.md)**, a plain-English tour of every part.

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

## Current best models (set in `lilycascade/settings.py`)

| Stage | Run folder | Settings |
|---|---|---|
| 1. Lily detector | `runs/lily_n416_baseline` | YOLO26n, input 416, confidence 0.60 |
| 2. Tip network | `runs/tips_w16_256_calibrated_v1` | TipUNet width 16, epoch 242, anther 0.70, stigma 0.60 |

Validation (21 photos, YOLO crops, `python evaluate/evaluate_cascade.py`):
anther precision 74.4% / recall 50.6%, stigma precision 89.7% / recall 59.1%.

## Common commands (run from this folder)

```sh
source .venv/bin/activate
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
python evaluate/compare_models.py --split test  # final numbers on the test photos
python evaluate/cluster_crop_failures.py        # clustering analysis
```

Note: `lilycascade/settings.py` still points the cascade and the Pi at the
pre-Project-2 tip model (`tips_w16_256_calibrated_v1`). The sweep winner
lives in `runs/experiments/e05_sigma3/`.

**Data and weights.** Photos, crops, the test set and all trained weights
(`.pt`, `.onnx`, NCNN files) are kept out of git by `.gitignore`; only the CVAT
label XML files in `datasets/annotations/` are tracked. They are available on
request.
