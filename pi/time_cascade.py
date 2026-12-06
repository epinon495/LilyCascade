"""Time the WHOLE cascade (YOLO + crops + tip network + drawing) on the Pi,
for several speed settings, on one photo. No camera needed.

Run ON THE PI, in ~/LilyCascade/pi with the venv active (about 3-5 minutes):

    python time_cascade.py --image some_lily_photo.jpg

Use a photo with 1-3 lilies in it, ideally one taken with the Arducam
(the preview page's "Save" button writes sessions/.../snapshot_*_raw.jpg).
The photo is resized to the camera's 1296 x 972 so the timing matches live use.

Each setting processes the photo --frames times and reports:
  FPS        frames per second of the whole loop (what the drone would get)
  YOLO ms    median stage-1 time per frame
  tip ms     median tip-network time per run (not per frame, when it is skipped)
  tips       anther + stigma points found on the last frame (should be equal
             across settings with a 256 px input; smaller inputs may differ)

Results are printed and saved as sessions/cascade_timing_<timestamp>.json.
"""
import argparse
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2

from cascade_runtime import Cascade

PI = Path(__file__).resolve().parent
MODELS = PI / "models"


def settings_to_try(lily, onnx, ncnn, include_torch):
    """(name, Cascade keyword arguments). Missing model files are skipped."""
    runs = []
    if include_torch and (MODELS / "tips.pt").exists():
        runs.append(("pytorch (old default)", dict(tip_model=MODELS / "tips.pt")))
    if onnx.exists():
        runs += [
            ("onnx", dict(tip_model=onnx)),
            ("onnx, tips every 3rd frame", dict(tip_model=onnx, tip_every=3)),
            ("onnx, background thread", dict(tip_model=onnx, tip_background=True, tip_threads=2)),
            ("onnx, 192 px input", dict(tip_model=onnx, tip_input_size=192)),
            ("onnx, 192 px + background", dict(tip_model=onnx, tip_input_size=192,
                                               tip_background=True, tip_threads=2)),
        ]
    if ncnn.exists():
        runs.append(("ncnn", dict(tip_model=ncnn)))
    return [(name, dict(lily_model=lily, **kw)) for name, kw in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--lily-model", type=Path, default=None,
                        help="Default: models/lily_ncnn_model if it exists, else models/lily.pt")
    parser.add_argument("--onnx", type=Path, default=MODELS / "tips_w16_256.onnx")
    parser.add_argument("--ncnn", type=Path, default=MODELS / "tips_w16_256.ncnn.param")
    parser.add_argument("--no-torch", action="store_true", help="Skip the old PyTorch baseline")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--max-flowers", type=int, default=3)
    parser.add_argument("--width", type=int, default=1296)
    parser.add_argument("--height", type=int, default=972)
    args = parser.parse_args()

    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"Could not read {args.image}")
    frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_AREA)
    lily = args.lily_model or (MODELS / "lily_ncnn_model" if (MODELS / "lily_ncnn_model").exists()
                               else MODELS / "lily.pt")
    print(f"{platform.node()} | lily model {lily.name} | {args.frames} frames per setting | "
          f"{args.width}x{args.height}\n")
    header = f"{'setting':<30}{'FPS':>6}{'YOLO ms':>9}{'tip ms':>8}{'tip age':>8}{'tips':>6}"
    print(header)
    print("-" * len(header))
    rows = []
    for name, kwargs in settings_to_try(lily, args.onnx, args.ncnn, not args.no_torch):
        cascade = Cascade(threads=args.threads, max_flowers=args.max_flowers, **kwargs)
        try:
            for _ in range(5):                       # warm-up
                cascade.process(frame)
            statuses = []
            start = time.perf_counter()
            for _ in range(args.frames):
                statuses.append(cascade.process(frame)[1])
            seconds = time.perf_counter() - start
        finally:
            cascade.close()
        tip_ms = [s["tip_model_ms"] for s in statuses if s["tip_model_ms"] is not None]
        ages = [s["tip_age_frames"] for s in statuses if s["tip_age_frames"] is not None]
        row = {"setting": name, "fps": round(args.frames / seconds, 2),
               "yolo_ms": round(statistics.median(s["detection_ms"] for s in statuses), 1),
               "tip_ms": round(statistics.median(tip_ms), 1) if tip_ms else None,
               "mean_tip_age_frames": round(statistics.mean(ages), 2) if ages else None,
               "flowers": statuses[-1]["processed_flowers"],
               "anther_tips": statuses[-1]["anther_tips"], "stigma_tips": statuses[-1]["stigma_tips"],
               "options": {k: str(v) for k, v in kwargs.items()}}
        rows.append(row)
        print(f"{name:<30}{row['fps']:>6.1f}{row['yolo_ms']:>9.0f}"
              f"{(row['tip_ms'] or 0):>8.0f}{(row['mean_tip_age_frames'] or 0):>8.1f}"
              f"{row['anther_tips'] + row['stigma_tips']:>6}", flush=True)

    if rows and rows[0]["flowers"] == 0:
        print("\nNOTE: YOLO found no lily in this photo, so the tip network never ran. Use a lily photo.")
    (PI / "sessions").mkdir(exist_ok=True)
    out = PI / "sessions" / f"cascade_timing_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"host": platform.node(), "image": str(args.image),
                               "frames": args.frames, "rows": rows}, indent=2))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
