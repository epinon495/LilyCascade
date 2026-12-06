# Which crops does the tip model fail on? (unsupervised part of Project 2)

Script: `evaluate/cluster_crop_failures.py` · Results: `runs/crop_clusters_v1/`

## The idea in plain English

The tip model (two-channel TipUNet, `runs/tips_w16_256_calibrated_v1`) is shaped like a U.
The left half shrinks a 256×256 crop down to a 32×32 grid with 128 numbers per cell
(the **bottleneck**, `model.bottom`). The right half grows that back into the two
heatmaps (anther, stigma). Everything the model "thinks" about a crop has to pass
through the bottleneck, so it is a good summary of how the model sees that crop.

1. **Describe each crop.** Run all 163 tip crops (116 train, 47 val) through the
   model once. A *forward hook* copies the bottleneck. For each of the 128
   channels we keep its average and its spread over the 32×32 grid, so every crop
   becomes a list of 256 numbers (an *embedding*).
2. **Group them without labels (the unsupervised step).** Standardise the 256
   numbers, compress them with PCA to 10 numbers (keeps 90% of the variation),
   then run k-means. k was picked by silhouette score (k=3: 0.35, k=4: 0.27,
   k=5/6: 0.19). No annotations are used in this step.
3. **Only then look at the labels.** Using the normal post-processing (peak
   thresholds anther 0.7 / stigma 0.6, 6 px match radius) count true positives,
   false positives and misses for every crop, and add them up per cluster.

## Result (validation crops, the ones the model never trained on)

| Cluster | What the crops look like | Val crops | Anther P / R | Stigma P / R |
|---|---|---|---|---|
| C0 | Clear, whole flower, centred, often with leaves | 20 | 0.72 / 0.81 | 0.83 / 0.95 |
| C1 | Busy or patterned background, side views, flowers cut off by the crop | 16 | 0.57 / 0.52 | 0.55 / 0.33 |
| C2 | Crops the model treats as "no tips here" | 11 | 0.90 / **0.23** | 1.00 / **0.20** |

Chart for the slide: `cluster_precision_recall.png`. Example crops per cluster:
`cluster_examples.png`. Feature-space map: `cluster_map.png`. Per-crop numbers:
`per_crop.csv`.

**What C2 is.** In the *training* set, C2 holds all 10 background crops and 10
flower crops with no labelled anther tips (far away, blurry, or tips hidden). So the model
learned "crops that look like this have nothing to find." Seven *validation*
close-ups of lilies on the red patterned chair (IMG_8038 to IMG_8055) land in the
same group, and the model goes quiet on them: it finds only 9 of 39 anther tips.
When it does fire there it is almost always right (precision 0.90), so the
failure mode is **missed tips, not false alarms**. The same chair appears in
training photos IMG_8028 to IMG_8036, which the model handles well, so this is
about pose and framing more than the chair itself.

**What did not work.** "Distance to the nearest cluster centre" (how unusual a
crop is) does *not* predict errors: Spearman correlation with errors per tip is
−0.07 on val. Cluster *membership* is the useful signal, not distance.

## How this could help on the Pi

The bottleneck is already computed in every forward pass, so finding a crop's
cluster costs a 256→10 matrix multiply and 3 distances (microseconds).
`cluster_model.npz` holds everything needed, and `assign_cluster()` in the
script does it with numpy only (checked: it reproduces all 163 assignments).

- **Recommended: a confidence flag.** If a crop lands in C2, treat "no tips
  found" as "can't tell" rather than "nothing there", and have the controller
  re-approach or change angle. This targets the misses that hurt CTRL.03/04.
- **Optional: skip work.** The encoder is about one third of the model's run
  time (8 ms of 25 ms per crop on a desktop CPU). Stopping after the encoder for
  C2 crops saves about two thirds of the CNN time for those crops, but would also
  throw away the 9 correct anther hits that C2 crops did produce. Only worth it
  if the Pi frame rate is the bottleneck.

## Caveats to say out loud

- Small numbers: 47 validation crops, 11 in C2. Treat the per-cluster scores as
  evidence of a pattern, not exact rates.
- The validation set was also used to pick the checkpoint and the thresholds,
  so it is not a fully untouched test set.
- Cluster names are my reading of `cluster_examples.png`; look at it and rename
  them with `--names` if you see it differently.

## Run it

```
python evaluate/cluster_crop_failures.py --dataset datasets/tip_crops_v2 \
    --run runs/tips_w16_256_calibrated_v1 --out runs/crop_clusters_v1 \
    --names "Clear full flower,Busy background / partial,Model sees 'no tips'"
```
Needs torch, numpy, pillow, scikit-learn, matplotlib (scikit-learn is not in your .venv yet: `pip install scikit-learn`). About 10 seconds on CPU.
`--k 4` forces a different number of clusters. The output folder must be new.
