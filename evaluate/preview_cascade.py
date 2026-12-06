"""Draw the cascade's predictions on one photo, so you can see what it does.

    python evaluate/preview_cascade.py                       # default validation photo
    python evaluate/preview_cascade.py path/to/photo.jpg --all-lilies

White box = YOLO lily. Yellow dot = anther tip. Blue dot = stigma tip.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find lilycascade/

import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from lilycascade import settings as S
from lilycascade.crops import heatmap_to_points, prepare_crop
from lilycascade.tip_model import image_to_tensor, load_tip_model

DEFAULT_PHOTO = S.DATASETS / "lily_v1" / "images" / "val" / "session02__IMG_8056.jpg"
COLORS = {"anther_tip": "yellow", "stigma_tip": "deepskyblue"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=Path, nargs="?", default=DEFAULT_PHOTO)
    parser.add_argument("--all-lilies", action="store_true",
                        help="Run the CNN on every lily, not just the most confident one")
    parser.add_argument("--output", type=Path, default=S.RUNS / "previews" / "cascade_preview.jpg")
    args = parser.parse_args()
    torch.set_num_threads(2)

    # 1. Stage 1: YOLO finds the lilies.
    detector = YOLO(S.LILY_WEIGHTS)
    result = detector.predict(source=str(args.photo), imgsz=S.LILY_IMAGE_SIZE,
                              conf=S.LILY_CONFIDENCE, device="cpu", verbose=False)[0]
    if len(result.boxes) == 0:
        raise SystemExit("YOLO found no lilies in this photo.")
    boxes = result.boxes.xyxy.cpu().tolist()
    if not args.all_lilies:
        boxes = [boxes[int(result.boxes.conf.argmax())]]
    photo = Image.fromarray(result.orig_img[:, :, ::-1].copy())

    # 2. Stage 2: crop each lily, run the tip CNN, map peaks back to the photo.
    model, checkpoint = load_tip_model(S.TIP_WEIGHTS)
    draw = ImageDraw.Draw(photo)
    for number, box in enumerate(boxes):
        crop, geometry = prepare_crop(photo, box)
        with torch.inference_mode():
            heatmaps = model(image_to_tensor(crop)).sigmoid()[0].numpy()
        draw.rectangle(box, outline="white", width=4)
        for channel, name in enumerate(S.TIP_CHANNELS):
            points = heatmap_to_points(heatmaps[channel], geometry, S.TIP_THRESHOLDS[name], number)
            print(f"lily {number}: {len(points)} {name} predictions")
            for point in points:
                x, y = point["xy"]
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=COLORS[name],
                             outline="black", width=2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    photo.save(args.output)
    print("Open this image:", args.output)


if __name__ == "__main__":
    main()
