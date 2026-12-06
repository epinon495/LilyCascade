"""Reading labels and scoring full-photo predictions (used by evaluate/)."""
import math
import xml.etree.ElementTree as ET

import numpy as np

from lilycascade.crops import prepare_crop
from lilycascade.settings import CROP_MARGIN, MATCH_RADIUS, TIP_CHANNELS


def read_cvat_points(path, labels=TIP_CHANNELS):
    """CVAT "images" XML -> {filename: ((width, height), {label: [(x, y), ...]})}."""
    annotations = {}
    for item in ET.parse(path).getroot().findall("image"):
        filename = item.attrib["name"]
        if filename in annotations:
            raise ValueError(f"Duplicate annotation for {filename}")
        width, height = int(item.attrib["width"]), int(item.attrib["height"])
        points = {name: [] for name in labels}
        for shape in item.findall("points"):
            label = shape.attrib["label"]
            if label not in points:
                raise ValueError(f"Unexpected point label {label!r} in {filename}")
            for pair in shape.attrib["points"].split(";"):
                x, y = map(float, pair.split(","))
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Point outside image in {filename}: {x}, {y}")
                points[label].append((x, y))
        annotations[filename] = ((width, height), points)
    return annotations


def read_yolo_boxes(path, width, height):
    """YOLO label file (class cx cy w h, normalised) -> pixel [x0, y0, x1, y1] lily boxes."""
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = map(float, line.split())
        if cls != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Expected valid lily-only boxes in {path}")
        boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height,
                      (cx + bw / 2) * width, (cy + bh / 2) * height])
    return boxes


def reference_points(image, boxes, points, margin=CROP_MARGIN):
    """Attach a fixed matching tolerance to every labelled tip.

    "Within 6 pixels" only makes sense at a known scale. Each tip borrows the
    scale of the smallest *labelled* lily box that contains it, as if that
    lily had been cropped to 256 x 256. Using the labelled boxes (not YOLO's)
    means a sloppy YOLO box can never make scoring easier.
    """
    geometries = [prepare_crop(image, box, margin)[1] for box in boxes]
    references = []
    for index, (x, y) in enumerate(points):
        containing = [g for g in geometries
                      if g["crop_xyxy"][0] <= x < g["crop_xyxy"][2]
                      and g["crop_xyxy"][1] <= y < g["crop_xyxy"][3]]
        if not containing:
            raise ValueError(f"Annotated tip {index} falls outside all labelled lily boxes.")
        chosen = min(containing, key=lambda g: (g["crop_xyxy"][2] - g["crop_xyxy"][0])
                     * (g["crop_xyxy"][3] - g["crop_xyxy"][1]))
        references.append({"id": index, "xy": [x, y], "scale_xy": chosen["scale_xy"]})
    return references


def match_candidates(candidates, references, radius=MATCH_RADIUS):
    """Greedy one-to-one matching for one photo and one tip type.

    Highest-score predictions go first and claim the nearest unclaimed label
    within `radius` (in reference-crop pixels). Leftover predictions are false
    positives (this includes the same tip found twice from overlapping lily
    boxes); leftover labels are false negatives.
    """
    remaining = set(range(len(references)))
    pairs, extra = [], []
    for p_index in sorted(range(len(candidates)), key=lambda i: -candidates[i]["score"]):
        prediction = candidates[p_index]

        def distance(t_index):
            target = references[t_index]
            return math.hypot((prediction["xy"][0] - target["xy"][0]) * target["scale_xy"][0],
                              (prediction["xy"][1] - target["xy"][1]) * target["scale_xy"][1])

        closest = min(remaining, key=distance) if remaining else None
        if closest is not None and distance(closest) <= radius:
            pairs.append({"prediction": p_index, "target": closest,
                          "error_reference_px": distance(closest)})
            remaining.remove(closest)
        else:
            extra.append(p_index)
    return {"tp": len(pairs), "fp": len(extra), "fn": len(remaining),
            "pairs": pairs, "extra_indices": extra, "missed_indices": sorted(remaining)}


def summarize(tp, fp, fn, errors=()):
    """Precision / recall / F1 plus localisation error in photo pixels."""
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "median_error_image_px": float(np.median(errors)) if len(errors) else None,
        "p95_error_image_px": float(np.percentile(errors, 95)) if len(errors) else None,
    }
