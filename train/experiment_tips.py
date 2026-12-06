"""Train the tip network with crops cut fresh from the photos every epoch.

    python train/experiment_tips.py --name e01_reproduce
    python train/experiment_tips.py --name e05_jitter --box-jitter 0.15

Why this exists (vs. train/train_tips.py): train_tips.py learns from a fixed
folder of crops made from the *hand-drawn* lily boxes, so the network only
ever sees perfectly framed lilies. On the drone the crops come from YOLO's
boxes, which are looser, tighter or shifted. Cutting crops on the fly lets us
change crop size, margin, Gaussian width and box jitter with a flag, so each
proposal hyperparameter can be tested one at a time.

Each epoch:
  1. For every lily box in the training photos (hand-drawn boxes, plus YOLO's
     boxes on the training photos if --yolo-train-boxes), cut a crop, after
     randomly moving each box edge by up to --box-jitter of the box size.
  2. Draw the target heatmap: a Gaussian bump (--sigma px) at every labelled
     tip that lands inside the crop.
  3. Flip / rotate / colour-jitter, then train with the weighted loss.
Every --eval-every epochs the model is scored END TO END on the validation
photos (YOLO crops, lilycascade/end_to_end.py), with the best peak threshold
per tip type. The epoch with the best macro F1 is saved as best.pt.
Training stops early if --patience epochs pass without a new best.

Note: validation photos pick the epoch and the thresholds, so validation
scores are optimistic. Use evaluate/compare_models.py --split test for the
honest number.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lilycascade import settings as S
from lilycascade import end_to_end as E
from lilycascade.scoring import read_cvat_points, read_yolo_boxes
from lilycascade.tip_model import TipUNet
from lilycascade.training import sparse_loss

DATA = ROOT / "datasets"


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run folder name under runs/experiments/")
    p.add_argument("--note", default="", help="one line: what this run changes")
    # data / crops
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--margin", type=float, default=0.10)
    p.add_argument("--sigma", type=float, default=2.0, help="Gaussian width at 256 px (scaled with crop size)")
    p.add_argument("--box-jitter", type=float, default=0.0, help="max edge shift, fraction of box size")
    p.add_argument("--yolo-train-boxes", action="store_true", help="also train on YOLO's boxes")
    p.add_argument("--extra-train", nargs="*", default=[], help="folders with images/ labels/ annotations/")
    p.add_argument("--repeats", type=int, default=2, help="crops per box per epoch")
    # augmentation
    p.add_argument("--augment", choices=("none", "basic", "strong", "camera"), default="basic",
                   help="basic = flips, 90-degree turns, brightness/contrast (as before); "
                        "strong = basic + colour shift, blur, noise; "
                        "camera = strong + Arducam look (low resolution, blue shadow cast, motion blur)")
    # model / optimiser
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--fg-weight", type=float, default=100.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=60,
                   help="stop after this many epochs without a new best (0 = never stop early)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------
# Training photos, kept in memory at a reduced size
# --------------------------------------------------------------------------
def load_training_photos(folders, max_box_side, detector=None):
    """List of dicts: image (H x W x 3 uint8), boxes, points per tip type.

    Photos are shrunk so the biggest lily is at most `max_box_side` pixels;
    crops are later shrunk further to crop size, so no detail is lost.
    """
    photos = []
    for images, labels, xmls in folders:
        annotations = {}
        for xml in xmls:
            annotations.update(read_cvat_points(xml))
        for path in sorted(Path(images).iterdir()):
            if path.suffix.lower() not in E.IMAGE_SUFFIXES:
                continue
            image = np.asarray(E.read_rgb(path))
            h, w = image.shape[:2]
            boxes = read_yolo_boxes(Path(labels) / f"{path.stem}.txt", w, h)
            points = annotations.get(path.name, ((w, h), {n: [] for n in S.TIP_CHANNELS}))[1]
            if boxes and path.name not in annotations:
                raise ValueError(f"{path.name} has lilies but no tip annotations")
            sources = [("labelled", b) for b in boxes]
            if detector is not None:
                found = detector.predict(source=str(path), imgsz=S.LILY_IMAGE_SIZE, conf=0.25,
                                         device="cpu", verbose=False)[0].boxes.xyxy.tolist()
                sources += [("yolo", b) for b in found]
            longest = max([max(b[2] - b[0], b[3] - b[1]) for _, b in sources] or [max(w, h) / 2])
            f = min(1.0, max_box_side / longest)
            small = cv2.resize(image, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else image
            photos.append({
                "name": path.name, "image": small,
                "sources": [(kind, [v * f for v in b]) for kind, b in sources],
                "points": [np.array(points[n], dtype=np.float32).reshape(-1, 2) * f for n in S.TIP_CHANNELS],
            })
    return photos


class OnlineCrops(Dataset):
    """One item = one lily box (or a random patch of a lily-free photo)."""

    def __init__(self, photos, a):
        self.photos, self.a = photos, a
        self.items = []
        for i, photo in enumerate(photos):
            if photo["sources"]:
                self.items += [(i, j) for j in range(len(photo["sources"]))] * a.repeats
            else:
                self.items.append((i, None))     # background photo -> "no tips here"
        self.sigma = a.sigma * a.crop_size / 256
        yy, xx = np.mgrid[:a.crop_size, :a.crop_size]
        self.grid = xx.astype(np.float32), yy.astype(np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        a, size = self.a, self.a.crop_size
        i, j = self.items[index]
        photo = self.photos[i]
        image = photo["image"]
        h, w = image.shape[:2]
        if j is None:   # random square patch from a photo with no lily
            side = random.uniform(0.3, 0.9) * min(w, h)
            x0, y0 = random.uniform(0, w - side), random.uniform(0, h - side)
            box = [x0, y0, x0 + side, y0 + side]
            margin = 0
        else:
            box = list(photo["sources"][j][1])
            bw, bh = box[2] - box[0], box[3] - box[1]
            if a.box_jitter:
                box[0] += random.uniform(-1, 1) * a.box_jitter * bw
                box[2] += random.uniform(-1, 1) * a.box_jitter * bw
                box[1] += random.uniform(-1, 1) * a.box_jitter * bh
                box[3] += random.uniform(-1, 1) * a.box_jitter * bh
                if box[2] - box[0] < 0.3 * bw or box[3] - box[1] < 0.3 * bh:
                    box = list(photo["sources"][j][1])
            margin = a.margin
        # Same geometry as lilycascade/crops.prepare_crop.
        bw, bh = box[2] - box[0], box[3] - box[1]
        left = max(0, math.floor(box[0] - margin * bw)); top = max(0, math.floor(box[1] - margin * bh))
        right = min(w, math.ceil(box[2] + margin * bw)); bottom = min(h, math.ceil(box[3] + margin * bh))
        cut = image[top:bottom, left:right]
        scale = size / max(cut.shape[1], cut.shape[0])
        rw, rh = max(1, round(cut.shape[1] * scale)), max(1, round(cut.shape[0] * scale))
        px, py = (size - rw) // 2, (size - rh) // 2
        canvas = np.full((size, size, 3), S.PAD_COLOR, dtype=np.uint8)
        canvas[py:py + rh, px:px + rw] = cv2.resize(cut, (rw, rh), interpolation=cv2.INTER_AREA)
        target = np.zeros((2, size, size), dtype=np.float32)
        xx, yy = self.grid
        for c, pts in enumerate(photo["points"]):
            for x, y in pts:
                if left <= x < right and top <= y < bottom:
                    cx, cy = (x - left) * rw / cut.shape[1] + px, (y - top) * rh / cut.shape[0] + py
                    target[c] = np.maximum(target[c], np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.sigma ** 2)))
        x = torch.from_numpy(canvas.transpose(2, 0, 1).astype(np.float32) / 255.0)
        y = torch.from_numpy(target)
        if a.augment != "none":
            x, y = augment(x, y, strong=a.augment in ("strong", "camera"))
            if a.augment == "camera":
                x = arducam_look(x)
        return x, y


def augment(x, y, strong):
    for dim in (-1, -2):
        if random.random() < 0.5:
            x, y = x.flip(dim), y.flip(dim)
    turns = random.randrange(4)
    x, y = torch.rot90(x, turns, (-2, -1)), torch.rot90(y, turns, (-2, -1))
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = (x - mean) * random.uniform(0.8, 1.2) + mean
    x = x * random.uniform(0.8, 1.2)
    if strong:
        gray = x.mean(0, keepdim=True)
        x = gray + (x - gray) * random.uniform(0.7, 1.3)                     # saturation
        x = x * torch.tensor([random.uniform(0.9, 1.1) for _ in range(3)])[:, None, None]  # white balance
        if random.random() < 0.3:                                             # slight defocus
            k = random.choice((3, 5))
            x = torch.from_numpy(cv2.GaussianBlur(x.permute(1, 2, 0).numpy(), (k, k), 0).transpose(2, 0, 1).copy())
        if random.random() < 0.3:                                             # sensor noise
            x = x + torch.randn_like(x) * random.uniform(0.0, 0.03)
    return x.clamp(0, 1), y.contiguous()


def arducam_look(x):
    """Make an iPhone crop look more like a Pi camera (OV5647) frame.

    Live Pi frames are 1296 x 972, soft, often motion-blurred, with a blue /
    purple cast in the shadows. Each effect is applied at random.
    """
    img = x.permute(1, 2, 0).numpy()
    size = img.shape[0]
    if random.random() < 0.7:     # lower resolution: shrink, then blow back up
        small = max(48, int(size * random.uniform(0.3, 0.7)))
        img = cv2.resize(cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA),
                         (size, size), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.3:     # hand-held motion blur along a random direction
        k = random.choice((5, 7, 9))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        img = cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))
    if random.random() < 0.6:     # blue/purple tint, strongest in dark areas
        shadow = 1 - img.mean(axis=2, keepdims=True)
        tint = np.array([random.uniform(0, 0.08), 0, random.uniform(0.05, 0.25)], np.float32)
        img = img + shadow * tint
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).clamp(0, 1)


# --------------------------------------------------------------------------
def main():
    a = options()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    folder = ROOT / "runs" / "experiments" / a.name
    if folder.exists():
        raise FileExistsError(f"{folder} exists; pick a new --name")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(vars(a), indent=2))

    detector = None
    if a.yolo_train_boxes:
        from ultralytics import YOLO
        detector = YOLO(str(S.LILY_WEIGHTS))
    sources = [(DATA / "lily_v1/images/train", DATA / "lily_v1/labels/train",
                [DATA / "annotations/tips_final/training_01.xml", DATA / "annotations/tips_final/training_02.xml"])]
    for extra in a.extra_train:
        extra = Path(extra)
        sources.append((extra / "images", extra / "labels", sorted((extra / "annotations").glob("*.xml"))))
    tick = time.time()
    photos = load_training_photos(sources, max_box_side=3 * a.crop_size, detector=detector)
    data = OnlineCrops(photos, a)
    loader = DataLoader(data, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                        persistent_workers=a.workers > 0, drop_last=True)
    device = a.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device, flush=True)
    val = E.load_photo_set(DATA / "lily_v1/images/val", DATA / "lily_v1/labels/val",
                           [DATA / "annotations/tips_final/validation.xml"], S.LILY_WEIGHTS)
    val_crops = E.build_crops(val, "yolo", a.crop_size, S.CROP_MARGIN)
    print(f"{len(photos)} training photos, {len(data)} crops per epoch, "
          f"{len(val_crops)} val YOLO crops; loaded in {time.time() - tick:.0f}s", flush=True)

    model = TipUNet(a.width).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, a.epochs)
                 if a.schedule == "cosine" else None)
    min_distance = S.MIN_PEAK_DISTANCE * a.crop_size / 256
    history, best = [], {"macro_f1": -1}
    try:
        train_loop(a, model, optimiser, scheduler, loader, device, val, val_crops,
                   min_distance, history, best, folder)
    except KeyboardInterrupt:
        print("Interrupted: best.pt holds the best epoch so far.", flush=True)
    (folder / "best.json").write_text(json.dumps(best, indent=2))
    print("best", json.dumps(best))


def train_loop(a, model, optimiser, scheduler, loader, device, val, val_crops,
               min_distance, history, best, folder):
    for epoch in range(1, a.epochs + 1):
        tick = time.time()
        model.train()
        total = 0.0
        for x, y in loader:
            optimiser.zero_grad(set_to_none=True)
            x, y = x.to(device), y.to(device)
            loss = sparse_loss(model(x), y, torch.ones(len(x), 2, device=device), [a.fg_weight] * 2)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(x)
        if scheduler:
            scheduler.step()
        row = {"epoch": epoch, "train_loss": total / (len(loader) * a.batch_size),
               "seconds": round(time.time() - tick, 1)}
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            model.eval()
            with torch.inference_mode():
                E.predict(lambda b: model(b.to(device)).sigmoid().cpu(), val_crops)
            thresholds = E.tune_thresholds(val, val_crops, min_distance)
            result = E.score(val, val_crops, thresholds, min_distance)
            row.update(thresholds=thresholds, macro_f1=E.macro_f1(result),
                       **{n: {k: result[n][k] for k in ("precision", "recall", "f1")} for n in S.TIP_CHANNELS})
            if row["macro_f1"] > best["macro_f1"]:
                best.clear(); best.update(row)
                torch.save({"schema_version": 2, "architecture": "TipUNet",
                            "target_channels": list(S.TIP_CHANNELS), "width": a.width,
                            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch,
                            "config": {**vars(a), "image_size": a.crop_size, "crop_size": a.crop_size},
                            "deployed_thresholds": thresholds, "val_result": result},
                           folder / "best.pt")
            print(f"epoch {epoch:3d} loss {row['train_loss']:.4f} | anther F1 {row['anther_tip']['f1']:.3f}"
                  f"@{thresholds['anther_tip']} stigma F1 {row['stigma_tip']['f1']:.3f}@{thresholds['stigma_tip']}"
                  f" | macro {row['macro_f1']:.3f} (best {best['macro_f1']:.3f} @ {best['epoch']}) "
                  f"[{row['seconds']}s/epoch]", flush=True)
        history.append(row)
        (folder / "history.json").write_text(json.dumps(history, indent=1))
        if a.patience and epoch - best.get("epoch", 0) >= a.patience:
            print(f"Early stop: no new best for {a.patience} epochs.", flush=True)
            break


if __name__ == "__main__":
    main()
