# A plain-English guide to the LilyCascade code

This guide explains what every part of the project does and why, without
assuming you wrote it. Read sections 1 and 2 first; the rest is reference.

---

## 1. The big picture

The drone needs to know **where the anther tips and stigma tips are** in the
camera image. Those tips are tiny (a few pixels in a 1296 x 972 frame), so
looking for them in the whole frame at once works badly. Instead the work is
split into two stages, a *cascade*:

1. **Stage 1, find the lilies.** A YOLO26n object detector draws a box around
   every lily. YOLO is good at whole objects and runs fast.
2. **Stage 2, find the tips inside each lily.** Each lily box is cut out and
   resized to 256 x 256 pixels, so the tips become big enough to see. A small
   convolutional network (`TipUNet`) looks at that crop and paints two
   *heatmaps*: one bright where it thinks anther tips are, one bright where it
   thinks stigma tips are. The bright spots (peaks) become tip coordinates,
   which are mapped back to the original frame.

Earlier versions had one model do everything (Project 1), then a stage-2 model
that only found anthers. The current stage 2 finds **both** anthers and
stigmas with one network that has two output channels.

---

## 2. Following one camera frame through the code

This is exactly what `pi/cascade_runtime.py` → `Cascade.process()` does, and
what `evaluate/evaluate_cascade.py` does for each validation photo.

| Step | What happens | Where |
|---|---|---|
| 1 | YOLO looks at the frame (shrunk to 416 px) and returns lily boxes with a confidence score. Boxes under 0.60 are dropped. | `detector.predict(...)` |
| 2 | Lilies are sorted by confidence; only the top `max_flowers` (3) go to stage 2, to keep the Pi fast. | `Cascade.process` |
| 3 | Each box is grown by 10% on every side (so tips on the edge of the petals aren't cut off), cut out, shrunk so the long side is 256 px, and centred on a gray 256 x 256 square ("letterboxing"). The exact numbers used are saved in a `geometry` dict. | `lilycascade/crops.py: prepare_crop` |
| 4 | All crops go through `TipUNet` in one batch. Output: for each crop, two 256 x 256 grids of numbers between 0 and 1. | `Cascade.run_tip_model` |
| 5 | For each heatmap, the gray padding is zeroed, and every pixel that is above the threshold (0.70 anther, 0.60 stigma) *and* is the highest value in its 3 x 3 neighbourhood becomes a candidate. Candidates closer than 4 px to a stronger one are dropped. | `lilycascade/tip_model.py: find_peaks`, `crops.py: heatmap_to_points` |
| 6 | Each peak is mapped from crop pixels back to frame pixels by undoing step 3 (subtract padding, divide by the scale, add the crop's top-left corner). | `crops.py: crop_to_photo` |
| 7 | Boxes and tips are drawn on the frame and logged as JSON. | `Cascade.process`, `pi/live_cascade.py` |

The single most important rule in this project: **steps 3, 5 and 6 must be
identical when building training data, evaluating, and running on the Pi.**
That is why they now live in one shared place, `lilycascade/`, instead of
being copied into five scripts.

---

## 3. Key ideas, explained

**Why heatmaps instead of boxes for tips?** A tip is a point, not an object
with a size. A heatmap lets the network say "here" with pixel precision, and
lets one crop contain any number of tips (zero, one, six...).

**Target heatmaps (what the network is taught to draw).** For each labelled
tip, the target has a small Gaussian "bump" (a soft round blob, sigma = 2 px)
centred on the tip, value 1 at the centre, fading to 0. Everywhere else is 0.
These are pre-computed and stored as `.npy` files in `datasets/tip_crops_v2/`.

**Two channels, two sigmoids.** The network's last layer outputs two numbers
per pixel. Each goes through its own sigmoid (squashes to 0–1). They are
independent, so a pixel could in principle be both. (A softmax would force
"anther *or* stigma *or* background" and was deliberately not used.)

**TipUNet (the network).** A "U-Net": the left side of the U repeatedly
halves the image (256 → 128 → 64 → 32) while adding filters, so deep layers
see the whole flower. The right side doubles it back up to 256. "Skip
connections" glue each down-level's output onto the matching up-level, so
fine detail is not lost, which is what makes pixel-accurate tips possible.
`width = 16` means 16 filters in the first layer (doubling each level);
about 489,000 parameters in total, tiny by modern standards, which is why it
can run on a Pi. GroupNorm is used instead of BatchNorm because batches are
small (4 in training, 1–3 on the Pi).

**The loss (how wrong is a prediction?).** `lilycascade/training.py:
sparse_loss`. It is squared error between predicted and target heatmaps, with
one twist: 99% of pixels are background, so a network that outputs all zeros
would already look good. Pixels on a tip bump are therefore weighted up to
101x (`foreground_weights: 100`).

**`channel_reviewed`.** Stigma labels were added later than anther labels. If
a crop had not been checked for stigmas, an empty stigma target would wrongly
teach "there is no stigma here". Each crop records which channels were
actually reviewed, and unreviewed channels are left out of the loss. (In the
current dataset every crop is reviewed for both.)

**Augmentation.** Each time a training crop is shown, it is randomly flipped,
rotated by 90° steps, and given slightly different contrast and brightness.
The target heatmap gets the same flip/rotation. This stretches 116 training
crops much further.

**Scoring: precision, recall, F1.** A predicted tip is *correct* (true
positive) if it is within 6 crop pixels of a labelled tip that no other
prediction has claimed yet (highest-scoring predictions claim first). Leftover
predictions are *false positives*, leftover labels are *false negatives*.
- precision = correct / all predictions ("when it says tip, how often is it right?")
- recall = correct / all labelled tips ("how many tips does it find?")
- F1 = their harmonic mean; macro F1 = average of anther F1 and stigma F1.

**Thresholds and the threshold sweep.** A higher peak threshold means fewer,
more confident predictions (precision up, recall down). During training, every
epoch is scored at thresholds 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, the best one is
picked per channel, and those F1s decide which epoch is saved as `best.pt`
(`checkpoint_selection: "threshold_sweep"`). The winning thresholds for the
final model are written to `suggested_thresholds.json`: that is where anther
0.70 and stigma 0.60 come from. These were tuned on the validation set, so
validation numbers are slightly optimistic; a fresh test set or the CTRL
trials give the honest number.

**Full-photo scoring vs. training scoring.** Training scores each crop
separately in crop pixels. `evaluate/evaluate_cascade.py` scores the whole
cascade on full photos: a tip missed because YOLO missed the lily counts as a
miss, and the same tip found twice from two overlapping lily boxes counts as
one correct + one false positive. To keep "6 pixels" meaningful in a 4000 px
photo, each labelled tip borrows the scale of the hand-labelled lily box it
sits in (`lilycascade/scoring.py: reference_points`).

---

## 4. Data pipeline (`data/`)

Run once, in order. Each step writes a *new* folder and refuses to overwrite.

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `prepare_lily_dataset.py` | Project 1 dataset (lily/anther/stigma boxes) | `datasets/lily_v1/` photos + lily-only YOLO labels (train/val split) |
| 2 | `build_anther_crops.py` | `lily_v1` + `annotations/anther_endpoints/*.xml` | `datasets/anther_crops_v1/`: 256 px crops, anther heatmaps, `manifest.json`, `review.html` |
| 3 | `add_stigma_points.py` | `anther_crops_v1` + `annotations/tips_final/*.xml` | `datasets/tip_crops_v2/`: same crops, 2-channel heatmaps (116 train / 47 val crops) |
| – | `count_annotations.py` | all CVAT XML | prints photo and point counts |

Step 3 keeps the exact crops, split and anther targets of step 2 and only adds
the stigma channel, with many safety checks (no edited anthers, no photo in
both train and val, every stigma inside some crop). Open `review.html` in each
output folder to eyeball the labels on the crops.

The `manifest.json` is the dataset's table of contents: one entry per crop
with its image, heatmap, split, points, `geometry` and `channel_reviewed`.

---

## 5. Training (`train/`)

**`train_lily.py`** fine-tunes the pretrained YOLO26n on `lily_v1` using
Ultralytics. The settings at the top match `runs/lily_n416_baseline`. Change
`RUN_NAME` before re-running.

**`train_tips.py`** trains TipUNet. All settings are in a JSON config:

| Config key | Meaning |
|---|---|
| `dataset`, `run_dir` | input dataset and output folder (relative to the config file) |
| `width` | filters in the first layer (8 or 16 tried; 16 is current best) |
| `epochs`, `patience` | max passes over the data; stop after this many epochs without improvement |
| `batch_size`, `learning_rate`, `weight_decay` | AdamW optimiser settings |
| `foreground_weights` | how much more tip pixels count than background (anther, stigma) |
| `augment` | random flips/rotations/brightness on training crops |
| `checkpoint_selection`, `threshold_sweep`, `selection_threshold` | how the best epoch is chosen (section 3) |
| `min_peak_distance`, `match_radius` | peak spacing and "correct" distance, in crop pixels |
| `seed`, `device`, `cpu_threads` | reproducibility and hardware |

`train/configs/tips_w16.json` reproduces the current best model
(`tips_w16_256_calibrated_v1`); give a new `--run-dir` to train again.
`--resume runs/<run>/last.pt` continues an interrupted run exactly.

A run folder contains `best.pt` (the model to use), `last.pt` (for resuming),
`history.json` (every epoch's scores), `results.png` (loss and F1 curves),
`threshold_sweep.json`, `suggested_thresholds.json`, `best_metrics.json`,
`validation_predictions/*.png` (target vs predicted heatmaps, worth a look),
and `source/` (a copy of the code that produced it).

---

## 6. Evaluation (`evaluate/`)

| Script | Use it to |
|---|---|
| `evaluate_cascade.py` | Get the headline numbers. Scores all 21 validation photos twice: with YOLO's boxes (what the drone sees) and with hand-drawn boxes (stage 2 alone). Writes `summary.json` and `per_photo.csv`. |
| `preview_cascade.py` | Draw boxes and tips on one photo to see what the model does. |
| `compare_yolo_thresholds.py` | Stage-1 only: precision/recall of YOLO at several confidence levels. |
| `review_lily_errors.py` | Stage-1 only: pictures of the lilies YOLO missed or invented. |
| `cluster_crop_failures.py` | Project 2's unsupervised part: groups crops by what the network "sees" (k-means on its internal features) and checks which groups it fails on. See `README_crop_clusters.md`. |

Reading the two modes in `evaluate_cascade.py`: if `labeled_boxes` recall is
much higher than `yolo` recall, stage 1 is losing lilies; if both are low,
stage 2 is the bottleneck.

---

## 7. The Pi (`pi/`)

See `pi/README.md` for setup. In short: `export_models.py` (on the Mac) copies
the weights into `pi/models/`; on the Pi, `live_cascade.py` grabs frames from
the Arducam in a background thread (always keeping only the newest frame),
sends each to `Cascade.process`, streams the annotated frame to a web page you
view through an SSH tunnel, and logs every result to `sessions/<time>/`.

---

## 8. What changed in this cleanup

| Before (`scripts/…`) | Now | Why |
|---|---|---|
| `two_channel_heatmap/heatmap_two_channel.py` | `lilycascade/tip_model.py` + `training.py` | Shared by training, evaluation and the Pi |
| `two_channel_heatmap/train_tips.py` and `tips_selection_update/train_tips.py` | `train/train_tips.py` | Two near-copies; kept the newer one (threshold-sweep selection, which produced the current model). Reformatted one statement per line, same behaviour. |
| `tips_selection_update/config_w*.json`, `two_channel_heatmap/train_config.json` | `train/configs/tips_w16.json`, `tips_w8.json` | |
| `two_channel_heatmap/build_tip_dataset.py` | `data/add_stigma_points.py` | |
| `build_heatmap_dataset.py` | `data/build_anther_crops.py` | |
| `evaluate_two_channel.py` + helpers from `validate_cascade.py` | `evaluate/evaluate_cascade.py` + `lilycascade/crops.py`, `scoring.py` | Reproduces the 2026-12-06 validation numbers exactly |
| `preview_two_channel.py` | `evaluate/preview_cascade.py` | Can now take any photo, all lilies |
| `deployment/pi_live_cascade/*` (one-channel anther model) | `pi/*` (two-channel) | Pi now finds stigmas too, with the evaluated thresholds |
| `heatmap_tools.py`, `train_heatmap.py`, `train_heatmap_resumable.py`, `validate_cascade.py`, `cascade_points.py`, `cascade_preview.py`, `preview_heatmap.py` | removed | Old one-channel (anther-only) model; superseded. Still in git history at commit `6f31327`. |
| `depth_test.py`, `yolo_to_ncnn.py` | removed / folded into `pi/export_models.py --ncnn` | Experiments |
| weights and `example.jpg` inside git | removed; `.gitignore` keeps photos, `runs/`, weights out | Repo stays small |

One behaviour fix on the Pi: the old runtime called YOLO with `rect=False`,
which shifts boxes slightly compared with evaluation. It now uses the same
settings as `evaluate_cascade.py`, so the Pi produces the same tips as the
scored pipeline (checked on a validation photo).

---

## 9. Moving your Mac folder onto this layout

Your current folder has lots of untracked files, so the cleanest switch is a
fresh clone with your data moved across (nothing is deleted):

```sh
cd ~/SeniorDesign
mv LilyCascade LilyCascade_old
git clone -b claude/project-thread-bynmam https://github.com/epinon495/LilyCascade.git LilyCascade
mv LilyCascade_old/runs LilyCascade_old/models LilyCascade_old/.venv LilyCascade/
mv LilyCascade_old/datasets/lily_v1 LilyCascade_old/datasets/anther_crops_v1 \
   LilyCascade_old/datasets/tip_crops_v2 LilyCascade/datasets/
cd LilyCascade && source .venv/bin/activate
python -m unittest discover -s tests && python evaluate/evaluate_cascade.py
```

The venv keeps working because its path is unchanged. Once the last command
prints the same numbers as before, `LilyCascade_old` can be deleted.

---

## 10. Glossary

- **Cascade**: two models in a row; the second only looks where the first pointed.
- **Crop / letterbox**: cutting out a box and padding it to a square without stretching.
- **Heatmap**: an image whose brightness means "how likely a tip is here".
- **Logit**: the network's raw output before the sigmoid squashes it to 0–1.
- **Peak**: a local maximum in the heatmap above the threshold, i.e. a predicted tip.
- **Epoch**: one pass over all training crops.
- **Checkpoint (`.pt`)**: saved network weights (plus settings and training state).
- **Validation set**: 21 photos (47 crops) never trained on, used to pick epochs and thresholds.
- **Precision / recall / F1**: see section 3.
