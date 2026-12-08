"""Score any tip model the way the drone uses it: whole photo in, tips out.

This is the one scoring routine for every before/after comparison, so all
models (the October anther-only baseline, the current two-channel model, and
every new experiment) are judged by exactly the same rules:

  1. Stage 1 (YOLO) finds lily boxes in a labelled photo.  Its boxes are
     computed once and cached, because they do not depend on the tip model.
  2. Each box is cut out with `prepare_crop` (same code the Pi uses).
  3. The tip model turns each crop into heatmaps; peaks above a threshold
     become tips, mapped back to photo pixels.
  4. `match_candidates` pairs predictions with labelled tips (6 px at 256
     crop scale) and we count TP / FP / FN over all photos.

Heatmaps are kept in memory, so trying many peak thresholds is cheap.

A labelled photo set is a folder with:
    images/<name>.jpg           the photos
    labels/<name>.txt           hand-drawn lily boxes (YOLO format, class 0)
plus one or more CVAT "images" XML files with anther_tip / stigma_tip points.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from lilycascade import settings as S
from lilycascade.crops import heatmap_to_points, prepare_crop
from lilycascade.scoring import (match_candidates, read_cvat_points, read_yolo_boxes,
                                 reference_points, summarize)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class LabelledPhoto:
    name: str
    image: Image.Image                     # full-resolution RGB photo
    labelled_boxes: list                   # hand-drawn lily boxes, photo pixels
    yolo_boxes: list = field(default_factory=list)
    references: dict = field(default_factory=dict)  # tip type -> labelled tips (+ scale)


def read_rgb(path):
    """Load a photo the same way YOLO does (cv2, EXIF rotation applied)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read {path}")
    return Image.fromarray(bgr[:, :, ::-1].copy())


def load_photo_set(images_dir, labels_dir, annotation_files, lily_weights=None,
                   lily_conf=S.LILY_CONFIDENCE, lily_imgsz=S.LILY_IMAGE_SIZE):
    """Read photos, labels and (optionally) run stage 1 on each one."""
    annotations = {}
    for xml in annotation_files:
        annotations.update(read_cvat_points(xml))
    detector = None
    if lily_weights is not None:
        from ultralytics import YOLO
        detector = YOLO(str(lily_weights))
    photos = []
    for path in sorted(Path(images_dir).iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name not in annotations:
            raise ValueError(f"{path.name} has no tip annotations")
        image = read_rgb(path)
        size, points = annotations[path.name]
        if image.size != size:
            raise ValueError(f"Photo and annotation sizes differ for {path.name}")
        boxes = read_yolo_boxes(Path(labels_dir) / f"{path.stem}.txt", *image.size)
        photo = LabelledPhoto(path.name, image, boxes)
        photo.references = {name: reference_points(image, boxes, points[name])
                            for name in S.TIP_CHANNELS}
        if detector is not None:
            result = detector.predict(source=str(path), imgsz=lily_imgsz, conf=lily_conf,
                                      device="cpu", verbose=False)[0]
            photo.yolo_boxes = result.boxes.xyxy.cpu().tolist()
        photos.append(photo)
    return photos


def build_crops(photos, mode="yolo", size=S.CROP_SIZE, margin=S.CROP_MARGIN):
    """Cut every box of every photo once. mode: 'yolo' or 'labelled'."""
    crops = []
    for photo_index, photo in enumerate(photos):
        boxes = photo.yolo_boxes if mode == "yolo" else photo.labelled_boxes
        for flower, box in enumerate(boxes):
            crop, geometry = prepare_crop(photo.image, box, margin, size)
            pixels = np.asarray(crop, dtype=np.float32) / 255.0
            crops.append({"photo": photo_index, "flower": flower, "geometry": geometry,
                          "tensor": torch.from_numpy(pixels.transpose(2, 0, 1).copy())})
    return crops


@torch.inference_mode()
def predict(model_fn, crops, batch_size=16):
    """Run the tip model on every crop; store 2 x S x S probability maps.

    `model_fn(batch)` must return probabilities shaped N x 2 x S x S
    (channel 0 anther, channel 1 stigma).
    """
    for start in range(0, len(crops), batch_size):
        chunk = crops[start:start + batch_size]
        maps = model_fn(torch.stack([c["tensor"] for c in chunk])).cpu().numpy()
        for crop, heatmaps in zip(chunk, maps):
            crop["heatmaps"] = heatmaps
    return crops


def score(photos, crops, thresholds, min_distance=S.MIN_PEAK_DISTANCE, channels=S.TIP_CHANNELS):
    """TP/FP/FN, precision, recall and F1 per tip type over all photos."""
    results = {}
    for channel, name in enumerate(S.TIP_CHANNELS):
        if name not in channels:
            continue
        tp = fp = fn = 0
        errors = []
        for photo_index, photo in enumerate(photos):
            predicted = []
            for crop in crops:
                if crop["photo"] == photo_index:
                    predicted += heatmap_to_points(crop["heatmaps"][channel], crop["geometry"],
                                                   thresholds[name], crop["flower"], min_distance)
            targets = photo.references[name]
            m = match_candidates(predicted, targets)
            tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
            errors += [float(np.hypot(predicted[p["prediction"]]["xy"][0] - targets[p["target"]]["xy"][0],
                                      predicted[p["prediction"]]["xy"][1] - targets[p["target"]]["xy"][1]))
                       for p in m["pairs"]]
        results[name] = summarize(tp, fp, fn, errors)
    return results


THRESHOLD_GRID = [round(t, 2) for t in np.arange(0.20, 0.951, 0.05)]


def tune_thresholds(photos, crops, min_distance=S.MIN_PEAK_DISTANCE, grid=THRESHOLD_GRID,
                    channels=S.TIP_CHANNELS):
    """Best-F1 peak threshold per tip type (ties -> higher precision, then higher threshold)."""
    best = {}
    for name in channels:
        options = []
        for t in grid:
            r = score(photos, crops, {name: t}, min_distance, channels=(name,))[name]
            options.append(((r["f1"] or 0, r["precision"] or 0, t), t))
        best[name] = max(options)[1]
    return best


def macro_f1(result, channels=S.TIP_CHANNELS):
    values = [result[name]["f1"] or 0 for name in channels]
    return float(np.mean(values))


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def stage1_stats(photos, iou=0.5):
    """Lily detection: a labelled lily is found if a YOLO box overlaps it with IoU >= 0.5."""
    found = extra = labelled = missed_photos = 0
    for photo in photos:
        unused = list(range(len(photo.yolo_boxes)))
        for box in photo.labelled_boxes:
            best = max(unused, key=lambda i: box_iou(box, photo.yolo_boxes[i]), default=None)
            if best is not None and box_iou(box, photo.yolo_boxes[best]) >= iou:
                found += 1
                unused.remove(best)
        extra += len(unused)
        labelled += len(photo.labelled_boxes)
        missed_photos += bool(photo.labelled_boxes) and not photo.yolo_boxes
    return {"labelled": labelled, "found": found, "extra": extra, "photos_missed": missed_photos,
            "recall": found / labelled if labelled else 0.0,
            "precision": found / (found + extra) if found + extra else 0.0}
