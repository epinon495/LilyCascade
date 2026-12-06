"""Time (and re-check) the tip model on the Pi: PyTorch vs ONNX vs NCNN.

Run ON THE PI, in ~/LilyCascade/pi with the venv active (about 3-5 minutes):

    python benchmark_tips.py

By default it uses every tip model it finds in pi/models/ (tips.pt,
tips_w16_256.onnx, tips_w16_256_int8.onnx, tips_w16_256.ncnn.param) and
val_crops_sample.npz. Pass --models / --torch-checkpoint to choose. Two parts:

1. ACCURACY (only with --val-sample): runs the 47 validation crops through each
   backend ON THE PI and prints precision / recall / F1 for anther and stigma
   tips (thresholds 0.7 / 0.6). All fp32 backends should match PyTorch; this
   catches any backend that behaves differently on ARM.

2. SPEED: median time per network call for each backend, thread count,
   batch size (1 or 3 flowers per frame) and input size (256 or 192 px).
     ms/call   time for ONE call (all crops of a frame together)
     ms/crop   ms/call divided by the batch size
     tip FPS   frames/second if the tip model were the ONLY work. Real cascade
               FPS is lower: YOLO, cropping and the preview also take time.

Results are printed and saved as pi/sessions/benchmark_<timestamp>.json.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PI = Path(__file__).resolve().parent
sys.path.insert(0, str(PI.parent))  # find lilycascade/
sys.path.insert(0, str(PI))
from export_tip_model import score_crops  # noqa: E402
from fast_tips import load_fast_tip_model  # noqa: E402
from lilycascade import settings as S  # noqa: E402

MODELS = PI / "models"


def cpu_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return None


def backend_name(path):
    name = Path(path).name
    if name.endswith(".param"):
        return "ncnn"
    return "onnx-int8" if "int8" in name else "onnx"


def time_it(fn, crops, repeats, warmup=3):
    for _ in range(warmup):
        fn(crops)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(crops)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


class TorchModel:
    """The original PyTorch path (what tips.pt runs), for comparison."""
    def __init__(self, checkpoint, threads):
        import torch
        from lilycascade.tip_model import load_tip_model
        self.torch = torch
        torch.set_num_threads(threads)
        self.model, _ = load_tip_model(checkpoint)

    def predict_batch(self, crops):
        x = np.stack([np.asarray(c) for c in crops]).transpose(0, 3, 1, 2)
        x = self.torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32) / 255)
        with self.torch.inference_mode():
            return self.model(x).sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    found = [p for p in (MODELS / "tips_w16_256.onnx", MODELS / "tips_w16_256_int8.onnx",
                         MODELS / "tips_w16_256.ncnn.param") if p.exists()]
    parser.add_argument("--models", type=Path, nargs="+", default=found,
                        help=".onnx and/or .ncnn.param files (default: all found in pi/models/)")
    parser.add_argument("--torch-checkpoint", type=Path,
                        default=MODELS / "tips.pt" if (MODELS / "tips.pt").exists() else None)
    parser.add_argument("--val-sample", type=Path,
                        default=MODELS / "val_crops_sample.npz" if (MODELS / "val_crops_sample.npz").exists() else None)
    parser.add_argument("--threads", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 192])
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if not args.models:
        parser.error("No .onnx/.ncnn.param model in pi/models/. Run pi/export_tip_model.py on the Mac first.")
    for path in args.models:
        if not path.exists():
            parser.error(f"Model not found: {path}")

    print(f"{platform.node()} {platform.machine()} python {platform.python_version()} "
          f"CPU temp {cpu_temp()} C\n")
    report = {"host": platform.node(), "machine": platform.machine(),
              "python": platform.python_version(), "accuracy": {}, "speed": []}

    # ---- 1. Accuracy on the Pi -------------------------------------------------
    if args.val_sample:
        sample = np.load(args.val_sample)
        images, records = sample["images"], json.loads(str(sample["records"]))
        candidates = [("pytorch", lambda: TorchModel(args.torch_checkpoint, 4))] if args.torch_checkpoint else []
        candidates += [(backend_name(p), lambda p=p: load_fast_tip_model(p, 4)) for p in args.models]
        print(f"ACCURACY on {len(records)} validation crops (thresholds {S.TIP_THRESHOLDS})")
        print(f"{'backend':<11}{'anther P/R/F1':>18}{'stigma P/R/F1':>18}")
        for name, make in candidates:
            model = make()
            heat = np.concatenate([model.predict_batch(list(images[i:i + 4]))
                                   for i in range(0, len(images), 4)])
            result, _ = score_crops(heat, records)
            report["accuracy"][name] = result
            a, s = result["anther_tip"], result["stigma_tip"]
            print(f"{name:<11}{a['precision']:>8.2f}/{a['recall']:.2f}/{a['f1']:.2f}"
                  f"{s['precision']:>8.2f}/{s['recall']:.2f}/{s['f1']:.2f}", flush=True)
        print()

    # ---- 2. Speed --------------------------------------------------------------
    rng = np.random.default_rng(0)
    crops_all = list(rng.integers(0, 255, (max(args.batches), 256, 256, 3), dtype=np.uint8))
    header = f"{'backend':<11}{'size':>5}{'threads':>8}{'batch':>6}{'ms/call':>9}{'ms/crop':>9}{'tip FPS':>9}"
    print("SPEED")
    print(header)
    print("-" * len(header))

    def row(backend, size, threads, batch, ms):
        report["speed"].append({"backend": backend, "input_size": size, "threads": threads, "batch": batch,
                                "ms_per_call": round(ms, 1), "ms_per_crop": round(ms / batch, 1),
                                "tip_only_fps": round(1000 / ms, 1)})
        print(f"{backend:<11}{size:>5}{threads:>8}{batch:>6}{ms:>9.1f}{ms / batch:>9.1f}{1000 / ms:>9.1f}",
              flush=True)

    for threads in args.threads:
        if args.torch_checkpoint:
            model = TorchModel(args.torch_checkpoint, threads)
            for batch in args.batches:
                row("pytorch", 256, threads, batch, time_it(model.predict_batch, crops_all[:batch], args.repeats))
        for path in args.models:
            for size in args.sizes:
                model = load_fast_tip_model(path, threads, size)
                for batch in args.batches:
                    row(backend_name(path), size, threads, batch,
                        time_it(model.predict_batch, crops_all[:batch], args.repeats))

    full = [r for r in report["speed"] if r["input_size"] == 256]
    best = min(full, key=lambda r: r["ms_per_crop"])
    print(f"\nFastest at full 256 px: {best['backend']}, {best['threads']} threads -> "
          f"{best['ms_per_crop']} ms per crop")
    torch_rows = [r for r in full if r["backend"] == "pytorch"]
    if torch_rows:
        baseline = min(torch_rows, key=lambda r: r["ms_per_crop"])
        print(f"PyTorch best: {baseline['ms_per_crop']} ms per crop "
              f"(speed-up {baseline['ms_per_crop'] / best['ms_per_crop']:.1f}x)")
    print(f"CPU temp at end: {cpu_temp()} C (the Pi 5 throttles near 85 C; use the fan/heatsink)")
    (PI / "sessions").mkdir(exist_ok=True)
    out = PI / "sessions" / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
