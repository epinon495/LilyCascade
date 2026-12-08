"""Before/after table: score several tip models end to end on the same photos.

    python evaluate/compare_models.py                       # val photos
    python evaluate/compare_models.py --split test          # held-out test photos
    python evaluate/compare_models.py --models runs/a/best.pt runs/b/best.pt

Every model sees the same YOLO crops and is scored by lilycascade/end_to_end.py.
For each model two rows are printed:
  as used    the peak thresholds the model was deployed with
  val-tuned  the thresholds with the best F1 on the validation photos
On --split test the val-tuned thresholds are found on val and then applied to
test unchanged; nothing is ever tuned on the test photos.

Writes runs/comparisons/<split>_<time>.json and .md.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from lilycascade import settings as S
from lilycascade import end_to_end as E
from lilycascade.tip_model import TipUNet

# name, checkpoint, thresholds it was deployed with, what it is
DEFAULT_MODELS = [
    ("P1 baseline (Oct, anther only)", "runs/anther_unet256_baseline/best.pt",
     {"anther_tip": 0.3}, "TinyUNet w16, 1 channel, no augmentation"),
    ("Two-channel w8", "runs/tips_w8_256_v1/best.pt",
     None, "anther + stigma, width 8"),
    ("Two-channel w16 (current)", "runs/tips_w16_256_calibrated_v1/best.pt",
     {"anther_tip": 0.7, "stigma_tip": 0.6}, "anther + stigma, width 16"),
]


def load_any(path):
    """Return (probability function, channels, crop size, deployed thresholds)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    width = state["enc1.0.weight"].shape[0]
    outputs = state["head.weight"].shape[0]
    model = TipUNet(width)
    if outputs == 1:                     # October anther-only TinyUNet
        model.head = nn.Conv2d(width, 1, 1)
    model.load_state_dict(state)
    model.eval()
    size = ckpt.get("config", {}).get("crop_size", ckpt.get("config", {}).get("image_size", 256))
    channels = S.TIP_CHANNELS if outputs == 2 else ("anther_tip",)

    def probabilities(batch):
        p = model(batch).sigmoid()
        if outputs == 1:
            p = torch.cat([p, torch.zeros_like(p)], dim=1)
        return p
    thresholds = ckpt.get("deployed_thresholds")
    return probabilities, channels, size, thresholds, ckpt


def photo_set(split, lily_weights, conf=S.LILY_CONFIDENCE):
    data = ROOT / "datasets"
    if split == "val":
        return E.load_photo_set(data / "lily_v1/images/val", data / "lily_v1/labels/val",
                                [data / "annotations/tips_final/validation.xml"], lily_weights, conf)
    test = data / "test_holdout"
    xmls = sorted((test / "annotations").glob("*.xml"))
    if not xmls:
        raise SystemExit("No test labels yet: export CVAT XML to datasets/test_holdout/annotations/ "
                         "and lily boxes (YOLO txt) to datasets/test_holdout/labels/.")
    return E.load_photo_set(test / "images", test / "labels", xmls, lily_weights, conf)


def fmt(r):
    if r is None or r["f1"] is None:
        return "n/a"
    return f"P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1']:.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--models", nargs="*", type=Path, help="extra checkpoints to add to the table")
    p.add_argument("--only", action="store_true", help="score only --models, not the defaults")
    p.add_argument("--lily-weights", type=Path, default=S.LILY_WEIGHTS)
    p.add_argument("--crop-mode", choices=("yolo", "labelled"), default="yolo")
    p.add_argument("--lily-conf", type=float, default=S.LILY_CONFIDENCE, help="stage-1 confidence cut-off")
    args = p.parse_args()
    torch.set_num_threads(4)

    models = [] if args.only else [(n, ROOT / c, t, d) for n, c, t, d in DEFAULT_MODELS]
    for path in args.models or []:
        models.append((path.parent.name, path, None, ""))

    val = photo_set("val", args.lily_weights, args.lily_conf)
    target = val if args.split == "val" else photo_set("test", args.lily_weights, args.lily_conf)
    lily = E.stage1_stats(target)
    print(f"Stage 1 at conf {args.lily_conf}: {lily['found']}/{lily['labelled']} labelled lilies found "
          f"(recall {lily['recall']:.2f}), {lily['extra']} extra boxes (precision {lily['precision']:.2f}), "
          f"{lily['photos_missed']} photos with a lily but no box", flush=True)
    rows = []
    for name, path, deployed, about in models:
        fn, channels, size, saved_thresholds, ckpt = load_any(path)
        deployed = deployed or saved_thresholds
        md = S.MIN_PEAK_DISTANCE * size / 256
        val_crops = E.predict(fn, E.build_crops(val, args.crop_mode, size))
        tuned = E.tune_thresholds(val, val_crops, md, channels=channels)
        crops = val_crops if target is val else E.predict(fn, E.build_crops(target, args.crop_mode, size))
        for label, thresholds in (("as used", deployed), ("val-tuned", tuned)):
            if not thresholds:
                continue
            result = E.score(target, crops, thresholds, md, channels)
            rows.append({"model": name, "thresholds_from": label, "thresholds": thresholds,
                         "checkpoint": str(path), "about": about or ckpt.get("config", {}).get("note", ""),
                         **result, "macro_f1": E.macro_f1(result, S.TIP_CHANNELS) if len(channels) == 2 else None})
            print(f"{name:34s} {label:9s} anther {fmt(result.get('anther_tip'))} | "
                  f"stigma {fmt(result.get('stigma_tip'))}", flush=True)

    out = ROOT / "runs" / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.split}_{args.crop_mode}_conf{args.lily_conf}_{datetime.now():%Y%m%d_%H%M%S}"
    (out / f"{stem}.json").write_text(json.dumps({"stage1": lily, "lily_conf": args.lily_conf, "rows": rows}, indent=2))
    lines = [f"# Tip models on {args.split} photos ({len(target)} photos, {args.crop_mode} crops, lily conf {args.lily_conf})", "",
             f"Stage 1: {lily['found']}/{lily['labelled']} lilies found (recall {lily['recall']:.2f}), "
             f"{lily['extra']} extra boxes (precision {lily['precision']:.2f}).", "",
             "| Model | Thresholds | Anther P | Anther R | Anther F1 | Stigma P | Stigma R | Stigma F1 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a, s = r.get("anther_tip"), r.get("stigma_tip")
        cell = lambda x, k: f"{x[k]:.2f}" if x and x[k] is not None else "n/a"
        thr = ", ".join(f"{k.split('_')[0]} {v}" for k, v in r["thresholds"].items())
        lines.append(f"| {r['model']} | {r['thresholds_from']} ({thr}) | {cell(a,'precision')} | "
                     f"{cell(a,'recall')} | {cell(a,'f1')} | {cell(s,'precision')} | {cell(s,'recall')} | {cell(s,'f1')} |")
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\nSaved", out / f"{stem}.md")


if __name__ == "__main__":
    main()
