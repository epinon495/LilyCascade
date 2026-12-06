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

## Speed and limits

Measured earlier: about 15 FPS with YOLO only, 4 to 6 FPS when the tip network
runs. `tip_model_ms` in the log shows how much of each frame the U-Net takes.
The camera thread keeps only the newest frame, so a slow frame never builds a
queue; the preview always shows the exact frame its boxes came from.

There is no tracking between frames, no merging of the same tip seen from two
overlapping lily boxes, no distance estimate and no autopilot link. Heatmap
scores are not calibrated probabilities.
