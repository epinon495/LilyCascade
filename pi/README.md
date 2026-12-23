# Running the cascade on the Raspberry Pi 5

Pi 5, 64-bit Raspberry Pi OS (Trixie), OV5647 Arducam on the ribbon connector.
The Pi runs the same code that `evaluate/evaluate_cascade.py` scores on the Mac:
crop geometry, the tip network and the peak finder are imported from
`../lilycascade/`, so the whole repository goes on the Pi (it is small; photos
and weights are not in git).

| File | What it does |
|---|---|
| `live_cascade.py` | Camera capture, the web preview page, saving sessions. Start here. |
| `cascade_runtime.py` | The ML: YOLO boxes, then one batched TipUNet call for the lilies, then peaks back to frame pixels. |
| `export_models.py` | Run on the Mac. Copies the chosen weights into `pi/models/` with checksums. |
| `export_tip_model.py` | Run on the Mac. Converts the tip network to ONNX (and optionally NCNN / int8) and checks it gives the same tips as PyTorch. |
| `fast_tips.py` | Runs the ONNX / NCNN tip network, and decides when it runs (every frame, every Nth frame, or in a background thread). |
| `benchmark_tips.py` | Run on the Pi. Times the tip network alone (PyTorch vs ONNX vs NCNN) and re-checks its accuracy on the Pi. |
| `time_cascade.py` | Run on the Pi. Times the whole cascade on one photo for each speed setting. |
| `monitor_pi.py` | Temperature, fan, throttling and timing monitor (run in a second SSH window). |

## 1. On the Mac: package the weights

```sh
cd ~/SeniorDesign/LilyCascade
python pi/export_models.py          # -> pi/models/lily.pt, tips.pt, model_manifest.json
```

This takes `runs/lily_n416_baseline/weights/best.pt` (stage 1) and
`runs/tips_w16_256_calibrated_v1/best.pt` (stage 2, two-channel), as set in
`lilycascade/settings.py`.

## 2. Put the code and weights on the Pi

```sh
# on the Pi, once:
git clone https://github.com/epinon495/LilyCascade.git ~/LilyCascade
# afterwards just: cd ~/LilyCascade && git pull

# from the Mac:
rsync -av pi/models/ YOUR_USER@YOUR_PI:~/LilyCascade/pi/models/
```

## 3. Install (on the Pi, once)

```sh
cd ~/LilyCascade/pi
sudo apt update
sudo apt install --no-install-recommends python3-venv python3-picamera2 libgl1 libglib2.0-0t64
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`--system-site-packages` lets the venv see the apt-installed Picamera2/libcamera.
Picamera2 is never installed from pip.

## 4. Run it

Open an SSH connection that forwards the preview page to your Mac:

```sh
ssh -L 127.0.0.1:8000:127.0.0.1:8000 YOUR_USER@YOUR_PI
cd ~/LilyCascade/pi && source .venv/bin/activate
python live_cascade.py --camera-only     # 1st time: check focus/colour, Ctrl+C to stop
python live_cascade.py                   # full cascade
```

Then open **http://localhost:8000** on the Mac.

- Blue box: lily found by YOLO. Gray box: lily skipped by `--max-flowers`.
- Yellow circle `A<flower>:<n>`: anther tip. Light-blue circle `S<flower>:<n>`: stigma tip.
- The button saves the raw frame, the annotated preview and the JSON coordinates.

Defaults (from `lilycascade/settings.py`): 1296 x 972 camera frame, YOLO input
416, lily confidence 0.60, 10% crop margin, 256 x 256 crop, anther threshold 0.70,
stigma threshold 0.60, at most 3 lilies get the tip network per frame (the most
confident ones, not the nearest).

```sh
python live_cascade.py --anther-threshold 0.8 --stigma-threshold 0.6
python live_cascade.py --max-flowers 1          # faster: tips for the best lily only
python live_cascade.py --lily-model models/lily_ncnn_model   # after export_models.py --ncnn
python live_cascade.py --source photo.jpg --max-frames 1     # offline check, no camera
python live_cascade.py --help
```

Every run writes `sessions/<timestamp>/` with `config.json`, one JSON line per
processed frame in `observations.jsonl` (boxes, `anther_tips`, `stigma_tips`,
`detection_ms`, `tip_model_ms`) and `latest_preview.jpg`. Those logs are what
the CTRL.03 / CTRL.04 trials are counted from.

## Making it faster (Pi timing test)

Before: about 15 FPS with YOLO only, 4 to 6 FPS once the tip network runs.
After: **10.4 FPS live with a lily in view**, up from 4.8 (2026-12-06, camera
capped at 15 FPS), using these settings:

```sh
python live_cascade.py --lily-model models/lily_ncnn_model \
    --tip-model models/tips_w16_256_int8.onnx --tip-every 3
```

The tip network does about 2.7 billion multiply-adds per lily crop, so on the
Pi's CPU it costs more than YOLO. Four things can be combined:

| Option | Flag | Accuracy cost |
|---|---|---|
| ONNX Runtime instead of PyTorch | `--tip-model models/tips_w16_256.onnx` | none (identical tips on all 47 val crops) |
| NCNN instead of PyTorch | `--tip-model models/tips_w16_256.ncnn.param` | none on the val crops |
| Tips on every Nth frame only | `--tip-every 3` | tips can be up to N-1 frames old |
| Tips in a background thread | `--tip-background --threads 2 --tip-threads 2` | tips are ~1 tip-run old; YOLO keeps its own pace |
| Smaller crops into the network | `--tip-input-size 192` | anther recall 0.60 -> 0.47 on val; stigma unchanged |
| Fewer lilies per frame | `--max-flowers 1` | only the most confident lily gets tips |

Which backend is fastest depends on the Pi's ARM CPU, so measure it:

**On the Mac** (once, after `pip install -r requirements.txt`):

```sh
cd ~/SeniorDesign/LilyCascade
python pi/export_models.py --ncnn          # lily.pt, tips.pt, lily_ncnn_model/
python pi/export_tip_model.py --int8       # tips_w16_256.onnx (+ int8), val_crops_sample.npz
rsync -av pi/models/ YOUR_USER@YOUR_PI:~/LilyCascade/pi/models/
```

`export_tip_model.py` stops with an error if the ONNX model's tips differ from
PyTorch's. It also prints the accuracy at 256/224/192/160/128 px inputs.

**On the Pi** (`cd ~/LilyCascade && git pull && cd pi && source .venv/bin/activate`,
then `pip install -r requirements.txt` once for onnxruntime):

```sh
# 1. Tip network alone: accuracy on the Pi + ms per crop for each backend (~4 min)
python benchmark_tips.py

# 2. Whole cascade on a lily photo, every speed setting (~4 min)
python time_cascade.py --image sessions/<some session>/snapshot_<...>_raw.jpg

# 3. Live, with the setting that won (example)
python live_cascade.py --lily-model models/lily_ncnn_model \
    --tip-model models/tips_w16_256.onnx --tip-background --threads 2 --tip-threads 2
```

Run `python monitor_pi.py` in a second SSH window during step 3 to watch the
temperature (the Pi 5 slows itself down near 85 C) and the per-frame timings.
Both scripts save JSON in `sessions/`; send those files back for the report.

Every frame's log line has `detection_ms`, `tip_model_ms` (the run whose tips
are shown), `tip_backend` and `tip_age_frames` (0 = tips from this frame).

## Limits

There is no tracking between frames, no merging of the same tip seen from two
overlapping lily boxes, no distance estimate and no autopilot link. Heatmap
scores are not calibrated probabilities.
