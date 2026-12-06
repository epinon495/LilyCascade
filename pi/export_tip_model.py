"""Export the two-channel tip U-Net to ONNX (and optionally NCNN / int8) and
prove the exported model gives the same answers as PyTorch. Run on the Mac.

    python pi/export_tip_model.py                 # ONNX only
    python pi/export_tip_model.py --int8 --ncnn   # also int8 ONNX and NCNN (pip install pnnx)

Writes into pi/models/:
  tips_w16_256.onnx            the network, dynamic batch and image size
  tips_w16_256_int8.onnx       (--int8) 8-bit version, calibrated on TRAIN crops
  tips_w16_256.ncnn.param/.bin (--ncnn) NCNN version
  val_crops_sample.npz         the validation crops + labels, so pi/benchmark_tips.py
                               can re-check accuracy ON THE PI
  tip_export_report.json       everything printed below

Checks, in order:
  1. Every validation crop through PyTorch and ONNX Runtime: largest heatmap
     difference, and whether the tip points (anther 0.7 / stigma 0.6) are identical.
  2. Precision / recall / F1 on the validation crops at input sizes 256 -> 128,
     i.e. the accuracy you give up for each speed-up from --tip-input-size.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PI = Path(__file__).resolve().parent
sys.path.insert(0, str(PI.parent))  # find lilycascade/
sys.path.insert(0, str(PI))

from fast_tips import resize_batch, upsample_heatmaps  # noqa: E402
from lilycascade import settings as S  # noqa: E402
from lilycascade.tip_model import find_peaks, load_tip_model  # noqa: E402
from lilycascade.training import match_points, valid_heatmap  # noqa: E402

MODELS = PI / "models"
STEM = "tips_w16_256"


def load_split(dataset, split):
    manifest = json.loads((dataset / "manifest.json").read_text())
    records = [r for r in manifest["samples"] if r["split"] == split and (dataset / r["image"]).exists()]
    if not records:
        return [], np.zeros((0, S.CROP_SIZE, S.CROP_SIZE, 3), np.uint8)
    images = np.stack([np.asarray(Image.open(dataset / r["image"]).convert("RGB"), dtype=np.uint8)
                       for r in records])
    return records, images


def score_crops(heatmaps, records, thresholds=S.TIP_THRESHOLDS):
    """Precision / recall / F1 per tip type, using the training script's rules.
    Returns (scores, peaks) where peaks[crop][channel] = [(x, y, score), ...]."""
    totals = {name: [0, 0, 0] for name in S.TIP_CHANNELS}
    all_peaks = []
    for heatmap, record in zip(heatmaps, records):
        crop_peaks = []
        for channel, name in enumerate(S.TIP_CHANNELS):
            peaks = find_peaks(valid_heatmap(heatmap[channel], record), thresholds[name], S.MIN_PEAK_DISTANCE)
            crop_peaks.append(peaks)
            if record["channel_reviewed"][channel]:
                tp, fp, fn, _ = match_points(peaks, record["points_xy"][channel], S.MATCH_RADIUS)
                for i, value in enumerate((tp, fp, fn)):
                    totals[name][i] += value
        all_peaks.append(crop_peaks)
    scores = {}
    for name, (tp, fp, fn) in totals.items():
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores[name] = {"precision": round(p, 4), "recall": round(r, 4),
                        "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4), "tp": tp, "fp": fp, "fn": fn}
    return scores, all_peaks


def run_session(session, images, size=S.CROP_SIZE, batch=8):
    out = []
    for start in range(0, len(images), batch):
        logits = session.run(None, {"crops": resize_batch(images[start:start + batch], size)})[0]
        out.append(upsample_heatmaps((1 / (1 + np.exp(-logits))).astype(np.float32), S.CROP_SIZE))
    return np.concatenate(out)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(scores):
    a, s = scores["anther_tip"], scores["stigma_tip"]
    return (f"anther {a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}   "
            f"stigma {s['precision']:.2f}/{s['recall']:.2f}/{s['f1']:.2f}   (P/R/F1)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tip-weights", type=Path, default=S.TIP_WEIGHTS)
    parser.add_argument("--dataset", type=Path, default=S.DATASETS / "tip_crops_v2")
    parser.add_argument("--out", type=Path, default=MODELS)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--int8", action="store_true", help="Also write an int8 ONNX model")
    parser.add_argument("--ncnn", action="store_true", help="Also write an NCNN model (pip install pnnx)")
    args = parser.parse_args()

    import onnxruntime as ort
    import torch

    model, checkpoint = load_tip_model(args.tip_weights)
    print(f"Loaded {args.tip_weights} (epoch {checkpoint.get('epoch')}, width {checkpoint['width']})")
    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / f"{STEM}.onnx"
    dummy = torch.zeros(1, 3, S.CROP_SIZE, S.CROP_SIZE)
    # Batch, height and width are left dynamic: the Pi sends 1-3 crops per
    # frame, and --tip-input-size can feed smaller crops.
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["crops"], output_names=["logits"],
                      dynamic_axes={"crops": {0: "batch", 2: "height", 3: "width"},
                                    "logits": {0: "batch", 2: "height", 3: "width"}},
                      opset_version=args.opset, do_constant_folding=True, dynamo=False)
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    records, images = load_split(args.dataset, "val")
    if not records:
        sys.exit(f"No validation crops found in {args.dataset}")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    # ---- 1. Same answers as PyTorch? ----
    x = resize_batch(images, S.CROP_SIZE)
    start = time.perf_counter()
    with torch.inference_mode():
        torch_heat = torch.sigmoid(model(torch.from_numpy(x))).numpy()
    torch_ms = (time.perf_counter() - start) * 1000 / len(x)
    start = time.perf_counter()
    onnx_heat = run_session(session, images)
    onnx_ms = (time.perf_counter() - start) * 1000 / len(x)
    max_diff = float(np.abs(torch_heat - onnx_heat).max())
    torch_scores, torch_peaks = score_crops(torch_heat, records)
    onnx_scores, onnx_peaks = score_crops(onnx_heat, records)
    identical = all([p[:2] for p in a] == [p[:2] for p in b]
                    for crop_a, crop_b in zip(torch_peaks, onnx_peaks) for a, b in zip(crop_a, crop_b))
    print(f"\n{len(records)} validation crops")
    print(f"Largest |PyTorch - ONNX| heatmap difference: {max_diff:.1e}")
    print(f"Identical tip points on every crop: {identical}")
    print(f"PyTorch: {fmt(torch_scores)}")
    print(f"ONNX:    {fmt(onnx_scores)}")
    print(f"(This computer: PyTorch {torch_ms:.0f} ms/crop, ONNX {onnx_ms:.0f} ms/crop. "
          "Pi timings come from pi/benchmark_tips.py.)")

    # ---- 2. Accuracy at smaller inputs ----
    print("\nAccuracy vs --tip-input-size")
    by_size = {}
    for size in (256, 224, 192, 160, 128):
        by_size[size], _ = score_crops(run_session(session, images, size), records)
        print(f"  {size:>3} px: {fmt(by_size[size])}")

    report = {"tip_weights": str(args.tip_weights), "tip_weights_sha256": sha256(args.tip_weights),
              "epoch": checkpoint.get("epoch"), "opset": args.opset, "thresholds": S.TIP_THRESHOLDS,
              "validation_crops": len(records), "max_abs_heatmap_diff": max_diff,
              "identical_tip_points": identical, "pytorch": torch_scores, "onnx": onnx_scores,
              "onnx_by_input_size": by_size, "files": {onnx_path.name: sha256(onnx_path)}}

    if args.int8:
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process
        _, calibration = load_split(args.dataset, "train")   # train crops, so val stays honest
        calibration = resize_batch(calibration if len(calibration) else images, S.CROP_SIZE)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.items = iter({"crops": calibration[i:i + 1]} for i in range(len(calibration)))

            def get_next(self):
                return next(self.items, None)

        prepared, int8_path = args.out / f"{STEM}.prep.onnx", args.out / f"{STEM}_int8.onnx"
        quant_pre_process(str(onnx_path), str(prepared))
        quantize_static(str(prepared), str(int8_path), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
        prepared.unlink()
        q_session = ort.InferenceSession(str(int8_path), options, providers=["CPUExecutionProvider"])
        report["int8"], _ = score_crops(run_session(q_session, images), records)
        report["files"][int8_path.name] = sha256(int8_path)
        print(f"\nint8:    {fmt(report['int8'])}")

    if args.ncnn:
        import shutil
        import pnnx
        work = args.out / "_pnnx"
        work.mkdir(exist_ok=True)
        pnnx.export(model, str(work / f"{STEM}.pt"), (dummy,), (torch.zeros(1, 3, 192, 192),))
        for suffix in (".ncnn.param", ".ncnn.bin"):
            shutil.move(str(work / f"{STEM}{suffix}"), str(args.out / f"{STEM}{suffix}"))
            report["files"][f"{STEM}{suffix}"] = sha256(args.out / f"{STEM}{suffix}")
        shutil.rmtree(work)
        print(f"Wrote {args.out / (STEM + '.ncnn.param')} and .ncnn.bin")

    np.savez_compressed(args.out / "val_crops_sample.npz", images=images, records=json.dumps(
        [{k: r[k] for k in ("id", "points_xy", "padding_xy", "resized_wh", "channel_reviewed")}
         for r in records]))
    (args.out / "tip_export_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {args.out / 'val_crops_sample.npz'} and {args.out / 'tip_export_report.json'}")
    if not identical or max_diff > 1e-3:
        sys.exit("ONNX output does NOT match PyTorch closely enough. Do not deploy it.")


if __name__ == "__main__":
    main()
