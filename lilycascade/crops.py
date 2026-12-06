"""Cutting a lily out of a photo for the CNN, and mapping tips back.

This is the "glue" between stage 1 and stage 2. The same code is used when
building the training crops, evaluating, and running live on the Pi; if the
crops were made differently in any of those places the CNN would see
something it was not trained on.
"""
import math

import numpy as np
from PIL import Image

from lilycascade.settings import CROP_MARGIN, CROP_SIZE, MIN_PEAK_DISTANCE, PAD_COLOR
from lilycascade.tip_model import find_peaks


def prepare_crop(image, box, margin=CROP_MARGIN, size=CROP_SIZE):
    """Cut out one lily and letterbox it to size x size.

    1. Grow the YOLO box by `margin` on every side (clipped to the photo).
    2. Shrink it so the longer side is `size` pixels, keeping its shape.
    3. Paste it in the middle of a gray square.

    Returns the square PIL image and a `geometry` dict that records exactly
    what was done, so points can be mapped back to the original photo.
    """
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    left = max(0, math.floor(x0 - margin * width))
    top = max(0, math.floor(y0 - margin * height))
    right = min(image.width, math.ceil(x1 + margin * width))
    bottom = min(image.height, math.ceil(y1 + margin * height))
    if right <= left or bottom <= top:
        raise ValueError("Empty flower crop.")
    cropped = image.crop((left, top, right, bottom))
    scale = size / max(cropped.size)
    rw = max(1, round(cropped.width * scale))
    rh = max(1, round(cropped.height * scale))
    px, py = (size - rw) // 2, (size - rh) // 2
    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    canvas.paste(cropped.resize((rw, rh), Image.Resampling.BILINEAR), (px, py))
    geometry = {
        "crop_xyxy": [left, top, right, bottom],   # where the crop came from in the photo
        "resized_wh": [rw, rh],                    # size of the photo part inside the square
        "padding_xy": [px, py],                    # gray border on the left / top
        "scale_xy": [rw / cropped.width, rh / cropped.height],
    }
    return canvas, geometry


def crop_to_photo(x, y, geometry):
    """Undo prepare_crop for one point: crop pixels -> original photo pixels."""
    px, py = geometry["padding_xy"]
    sx, sy = geometry["scale_xy"]
    left, top = geometry["crop_xyxy"][:2]
    return (x - px) / sx + left, (y - py) / sy + top


def heatmap_to_points(heatmap, geometry, threshold, flower_number=0,
                      min_distance=MIN_PEAK_DISTANCE):
    """Find peaks in one heatmap channel and return them in photo pixels.

    The gray padding is zeroed first so a peak can never land outside the
    real photo.
    """
    px, py = geometry["padding_xy"]
    rw, rh = geometry["resized_wh"]
    masked = np.zeros_like(heatmap)
    masked[py:py + rh, px:px + rw] = heatmap[py:py + rh, px:px + rw]
    points = []
    for x, y, score in find_peaks(masked, threshold, min_distance):
        points.append({"xy": list(crop_to_photo(x, y, geometry)),
                       "crop_xy": [x, y], "score": score,
                       "flower_number": flower_number})
    return points
