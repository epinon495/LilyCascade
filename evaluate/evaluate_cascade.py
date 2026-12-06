"""Score the full cascade (YOLO lily boxes -> two-channel tip CNN) on the
21 labelled validation photos.

Run from the LilyCascade folder:
    python evaluate/evaluate_cascade.py
Optional: --anther-threshold 0.7 --stigma-threshold 0.6 --output-dir runs/my_eval

Each photo is scored twice:
  yolo            crops come from YOLO's boxes   (what the drone will see)
  labeled_boxes   crops come from the hand-drawn lily boxes (CNN on its own,
                  without stage-1 mistakes)
Comparing the two tells you how much error comes from each stage.
Writes per_photo.csv and summary.json to a new runs/two_channel_validation_* folder.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find lilycascade/

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from lilycascade import settings as S
from lilycascade.crops import heatmap_to_points, prepare_crop
from lilycascade.scoring import (match_candidates, read_cvat_points, read_yolo_boxes,
                                 reference_points, summarize)
from lilycascade.tip_model import image_to_tensor, load_tip_model

CROP_MODES = ("yolo", "labeled_boxes")


def predict_tips(photo, boxes, model, thresholds):
    """Run the CNN once per lily box; return tips in original-photo pixels."""
    predictions = {name: [] for name in S.TIP_CHANNELS}
    for flower_number, box in enumerate(boxes):
        crop, geometry = prepare_crop(photo, box)
        with torch.inference_mode():
            heatmaps = model(image_to_tensor(crop)).sigmoid()[0].cpu().numpy()
        for channel, name in enumerate(S.TIP_CHANNELS):
            predictions[name].extend(
                heatmap_to_points(heatmaps[channel], geometry, thresholds[name], flower_number))
    return predictions


def percent(value):
    return f"{value:.1%}" if value is not None else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=S.PROJECT_ROOT)
    parser.add_argument("--tip-weights", type=Path, default=None,
                        help=f"Default: runs/{S.TIP_RUN}/best.pt")
    parser.add_argument("--lily-weights", type=Path, default=None,
                        help=f"Default: runs/{S.LILY_RUN}/weights/best.pt")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--anther-threshold", type=float, default=S.TIP_THRESHOLDS["anther_tip"])
    parser.add_argument("--stigma-threshold", type=float, default=S.TIP_THRESHOLDS["stigma_tip"])
    args = parser.parse_args()
    if not all(0 < t <= 1 for t in (args.anther_threshold, args.stigma_threshold)):
        parser.error("Tip thresholds must be in (0, 1].")

    root = args.project_root.expanduser().resolve()
    thresholds = dict(zip(S.TIP_CHANNELS, (args.anther_threshold, args.stigma_threshold)))
    dataset = root / "datasets" / "lily_v1"
    annotations_path = root / "datasets" / "annotations" / "tips_final" / "validation.xml"
    annotations = read_cvat_points(annotations_path)
    photos = sorted(p for p in (dataset / "images" / "val").iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos or {p.name for p in photos} != set(annotations):
        raise ValueError("Validation photo filenames must match the entries in validation.xml.")

    torch.set_num_threads(2)
    yolo_path = args.lily_weights or root / "runs" / S.LILY_RUN / "weights" / "best.pt"
    cnn_path = args.tip_weights or root / "runs" / S.TIP_RUN / "best.pt"
    detector = YOLO(yolo_path)
    model, checkpoint = load_tip_model(cnn_path)

    rows = []
    all_errors = defaultdict(list)
    for photo_index, path in enumerate(photos, start=1):
        # Let YOLO load the photo so the orientation matches what it saw.
        detection = detector.predict(source=str(path), imgsz=S.LILY_IMAGE_SIZE,
                                     conf=S.LILY_CONFIDENCE, device="cpu", verbose=False)[0]
        photo = Image.fromarray(detection.orig_img[:, :, ::-1].copy())
        expected_size, labels = annotations[path.name]
        if photo.size != expected_size:
            raise ValueError(f"Photo and annotation dimensions differ for {path.name}.")

        labeled_boxes = read_yolo_boxes(dataset / "labels" / "val" / f"{path.stem}.txt", *photo.size)
        references = {name: reference_points(photo, labeled_boxes, labels[name])
                      for name in S.TIP_CHANNELS}
        boxes_by_mode = {"yolo": detection.boxes.xyxy.cpu().tolist(),
                         "labeled_boxes": labeled_boxes}
        print(f"[{photo_index}/{len(photos)}] {path.name}: "
              f"{len(boxes_by_mode['yolo'])} YOLO boxes", flush=True)

        for mode, boxes in boxes_by_mode.items():
            predictions = predict_tips(photo, boxes, model, thresholds)
            for name in S.TIP_CHANNELS:
                targets, predicted = references[name], predictions[name]
                matches = match_candidates(predicted, targets)
                errors = [math.dist(predicted[p["prediction"]]["xy"], targets[p["target"]]["xy"])
                          for p in matches["pairs"]]
                all_errors[mode, name].extend(errors)
                rows.append({"photo": path.name, "crop_mode": mode, "tip_class": name,
                             "boxes": len(boxes), "labeled_tips": len(targets),
                             **summarize(matches["tp"], matches["fp"], matches["fn"], errors)})

    summary = {}
    for mode in CROP_MODES:
        summary[mode] = {}
        print(f"\n{mode}")
        for name in S.TIP_CHANNELS:
            selected = [r for r in rows if r["crop_mode"] == mode and r["tip_class"] == name]
            counts = [sum(r[key] for r in selected) for key in ("tp", "fp", "fn")]
            result = summarize(*counts, all_errors[mode, name])
            summary[mode][name] = result
            print(f"  {name}: TP {result['tp']}, FP {result['fp']}, FN {result['fn']} | "
                  f"precision {percent(result['precision'])} | recall {percent(result['recall'])} | "
                  f"F1 {percent(result['f1'])}")
        f1s = [summary[mode][name]["f1"] for name in S.TIP_CHANNELS]
        summary[mode]["macro_f1"] = float(np.mean(f1s)) if None not in f1s else None
        print(f"  Macro F1: {percent(summary[mode]['macro_f1'])}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output_dir or root / "runs" / f"two_channel_validation_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per_photo.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "validation_photos": len(photos),
        "annotations": str(annotations_path),
        "yolo_checkpoint": str(yolo_path),
        "cnn_checkpoint": str(cnn_path),
        "cnn_epoch": checkpoint["epoch"],
        "tip_thresholds": thresholds,
        "yolo_confidence": S.LILY_CONFIDENCE,
        "yolo_image_size": S.LILY_IMAGE_SIZE,
        "crop_margin": S.CROP_MARGIN,
        "match_radius_reference_crop_px": S.MATCH_RADIUS,
        "matching": "One-to-one within photo and class, ordered by prediction confidence. "
                    "Repeated predictions are false positives. Missing YOLO crops can cause false negatives.",
        "localization_error": "Original-photo pixels, computed on matched predictions.",
        "summary": summary,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nReports saved in {output}")


if __name__ == "__main__":
    main()
