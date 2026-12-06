"""The stage-2 network (TipUNet) and the peak finder that reads its output.

This file only needs torch and numpy, so the Raspberry Pi imports it too.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lilycascade.settings import TIP_CHANNELS


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions, each followed by GroupNorm and ReLU.

    GroupNorm (rather than BatchNorm) behaves the same with batch size 4 in
    training and batch size 1 on the Pi.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels), nn.ReLU(),
    )


class TipUNet(nn.Module):
    """A small U-Net: 3 x 256 x 256 crop in, 2 x 256 x 256 heatmaps out.

    The encoder shrinks the image three times (256 -> 128 -> 64 -> 32) so the
    network can see the whole flower; the decoder grows it back and the skip
    connections (torch.cat) give back the fine detail needed to place a tip to
    within a few pixels. Output channel 0 is anther tips, channel 1 is stigma
    tips. Each channel gets its own sigmoid, so a crop can have zero, one or
    many tips of each kind. `width` is the number of filters in the first layer
    (the current best model uses 16, about 489k parameters).

    The attribute names (enc1 ... head) must not change: they are the keys
    stored inside the saved best.pt files.
    """

    def __init__(self, width=16):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("Width must be a positive multiple of four")
        self.width = width
        self.enc1 = conv_block(3, width)
        self.enc2 = conv_block(width, width * 2)
        self.enc3 = conv_block(width * 2, width * 4)
        self.bottom = conv_block(width * 4, width * 8)
        self.dec3 = conv_block(width * 12, width * 4)
        self.dec2 = conv_block(width * 6, width * 2)
        self.dec1 = conv_block(width * 3, width)
        self.head = nn.Conv2d(width, len(TIP_CHANNELS), 1)
        # Start every pixel at sigmoid(-2) ~ 0.12, i.e. "probably no tip here".
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, image):
        a = self.enc1(image)                       # 256 x 256
        b = self.enc2(F.max_pool2d(a, 2))          # 128 x 128
        c = self.enc3(F.max_pool2d(b, 2))          # 64 x 64
        z = self.bottom(F.max_pool2d(c, 2))        # 32 x 32
        z = self.dec3(torch.cat((upsample(z, c), c), dim=1))
        z = self.dec2(torch.cat((upsample(z, b), b), dim=1))
        z = self.dec1(torch.cat((upsample(z, a), a), dim=1))
        return self.head(z)                        # raw scores (logits)


def upsample(tensor, skip):
    return F.interpolate(tensor, size=skip.shape[-2:], mode="bilinear", align_corners=False)


def load_tip_model(path, device="cpu"):
    """Load a best.pt / last.pt written by train/train_tips.py."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["target_channels"]) != TIP_CHANNELS:
        raise ValueError(f"{path} has channels {checkpoint['target_channels']}, expected {TIP_CHANNELS}")
    model = TipUNet(width=checkpoint["width"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def image_to_tensor(rgb_image):
    """PIL RGB image -> 1 x 3 x H x W float tensor in [0, 1]."""
    pixels = np.asarray(rgb_image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)


def find_peaks(heatmap, threshold=0.5, min_distance=4):
    """Turn one heatmap channel into a list of (x, y, score) points.

    A pixel is a peak if it is at least `threshold` and is the largest value
    in its 3 x 3 neighbourhood. Peaks are then taken highest-score first, and
    any peak within `min_distance` pixels of one already kept is dropped.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(heatmap, dtype=np.float32))[None, None]
    local_max = F.max_pool2d(tensor, 3, stride=1, padding=1)[0, 0].numpy()
    ys, xs = np.where((heatmap >= threshold) & (heatmap == local_max))
    peaks = []
    for i in np.argsort(-heatmap[ys, xs], kind="stable"):
        x, y = int(xs[i]), int(ys[i])
        if all((x - px) ** 2 + (y - py) ** 2 > min_distance ** 2 for px, py, _ in peaks):
            peaks.append((x, y, float(heatmap[y, x])))
    return peaks
