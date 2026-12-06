"""Pieces only needed for training the tip network.

The crops and target heatmaps are made ahead of time by
data/build_anther_crops.py + data/add_stigma_points.py and listed in
datasets/tip_crops_v2/manifest.json. Each sample in that manifest has:
  image             path to the 256 x 256 crop (.jpg)
  heatmap           path to a 2 x 256 x 256 target (.npy): a small Gaussian
                    "bump" (sigma 2 px) at every labelled tip, 0 elsewhere
  points_xy         [anther points, stigma points] in crop pixels
  channel_reviewed  [True/False, True/False]: was this crop actually checked
                    for that tip type? Unchecked channels are left out of the
                    loss so a missing label is never taught as "no tip here".
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from lilycascade.settings import TIP_CHANNELS

CHANNELS = list(TIP_CHANNELS)


class TipDataset(Dataset):
    """Reads one split ("train" or "val") of a tip-crop dataset."""

    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["target_channels"] != CHANNELS:
            raise ValueError(f"Expected channels {CHANNELS}")
        self.records = [r for r in self.manifest["samples"] if r["split"] == split]
        if not self.records:
            raise ValueError(f"Empty split: {split}")
        self.augment = augment and split == "train"
        self.size = self.manifest["image_size"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["image"]) as image:
            x = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        y = np.load(self.root / record["heatmap"], allow_pickle=False)
        if x.shape != (self.size, self.size, 3) or y.shape != (2, self.size, self.size):
            raise ValueError(f"Bad sample shape: {record['id']}")
        if not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise ValueError("Invalid heatmap values")
        x = torch.from_numpy(x.transpose(2, 0, 1).copy())
        y = torch.from_numpy(y.astype(np.float32))
        known = torch.tensor(record["channel_reviewed"], dtype=torch.float32)

        if self.augment:
            # The same flip/rotation is applied to the photo and its target
            # so the tips stay on top of the bumps.
            for dim in (-1, -2):
                if torch.rand(()).item() < 0.5:
                    x, y = x.flip(dim), y.flip(dim)
            turns = torch.randint(0, 4, ()).item()
            x = torch.rot90(x, turns, (-2, -1))
            y = torch.rot90(y, turns, (-2, -1))
            # Random contrast (0.8-1.2x around the mean) then brightness (0.8-1.2x).
            mean = x.mean(dim=(-2, -1), keepdim=True)
            x = (x - mean) * (0.8 + 0.4 * torch.rand(()).item()) + mean
            x = (x * (0.8 + 0.4 * torch.rand(()).item())).clamp(0, 1)
        return x, y, known, index


def sparse_loss(logits, targets, known, foreground_weights):
    """Weighted squared error between predicted and target heatmaps.

    Almost every pixel is background, so a network that outputs all zeros
    would already score well on plain squared error. Pixels on a tip bump are
    therefore weighted (1 + 100 * target), i.e. up to 101x. Each tip type
    contributes equally, and crops whose channel was not reviewed add nothing.
    """
    weights = torch.as_tensor(foreground_weights, device=logits.device,
                              dtype=logits.dtype)[None, :, None, None]
    per_pair = ((logits.sigmoid() - targets).square() * (1 + weights * targets)).mean((-2, -1))
    counts = known.sum(0)
    by_channel = (per_pair * known).sum(0) / counts.clamp_min(1)
    active = counts > 0
    return by_channel[active].mean() if active.any() else logits.sum() * 0


def valid_heatmap(heatmap, record):
    """Zero the gray padding so peaks can only come from the real photo."""
    x, y = record["padding_xy"]
    w, h = record["resized_wh"]
    masked = np.zeros_like(heatmap)
    masked[y:y + h, x:x + w] = heatmap[y:y + h, x:x + w]
    return masked


def match_points(peaks, targets, radius):
    """Score one crop: (true positives, false positives, false negatives, errors).

    Peaks are taken highest-score first; each claims the nearest unclaimed
    label if it is within `radius` crop pixels. A label can be claimed once.
    """
    available = set(range(len(targets)))
    errors = []
    for x, y, _ in peaks:
        if not available:
            break
        i = min(available, key=lambda i: (x - targets[i][0]) ** 2 + (y - targets[i][1]) ** 2)
        d = math.hypot(x - targets[i][0], y - targets[i][1])
        if d <= radius:
            available.remove(i)
            errors.append(d)
    n = len(errors)
    return n, len(peaks) - n, len(targets) - n, errors
