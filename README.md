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
