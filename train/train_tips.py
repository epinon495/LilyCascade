"""Train the stage-2 two-channel tip network (TipUNet).

    python train/train_tips.py --config train/configs/tips_w16.json
    python train/train_tips.py --config train/configs/tips_w16.json --resume runs/<run>/last.pt

What one epoch does:
  1. Show every training crop once (in batches of 4, randomly flipped,
     rotated and brightness/contrast-jittered) and nudge the weights to make
     the predicted heatmaps look more like the target heatmaps (sparse_loss).
  2. Predict heatmaps for every validation crop, turn them into points with
     find_peaks, and count correct / extra / missed tips per channel.
  3. Pick, for each channel, the peak threshold (from `threshold_sweep`)
     with the best F1, and average the two F1s ("selection macro F1").
  4. If that average beat every earlier epoch, save best.pt. Always save last.pt.
  5. Stop early if there has been no improvement for `patience` epochs.

At the end it reloads best.pt and writes results.png, threshold_sweep.json,
suggested_thresholds.json (the numbers to use on the Pi), best_metrics.json
and preview images. An existing run folder is never overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # find lilycascade/

import numpy as np
import torch
from torch.utils.data import DataLoader

from lilycascade.tip_model import TipUNet, find_peaks
from lilycascade.training import CHANNELS, TipDataset, match_points, sparse_loss, valid_heatmap

SOURCE_FILES = [Path(__file__).resolve(), ROOT / "lilycascade" / "tip_model.py",
                ROOT / "lilycascade" / "training.py"]
# Settings that may change when resuming a run; everything else must match.
RESUME_MAY_CHANGE = ("epochs", "device", "run_dir", "max_preview_images")


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def configure():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "train" / "configs" / "tips_w16.json")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--checkpoint-selection", choices=("fixed", "threshold_sweep"))
    p.add_argument("--resume", type=Path, help="last.pt of an unfinished run")
    args = p.parse_args()

    c = json.loads(args.config.read_text())
    # "fixed" = choose best epoch by F1 at selection_threshold (0.5) only;
    # "threshold_sweep" = by F1 at each channel's best threshold (current default).
    c.setdefault("checkpoint_selection", "fixed")
    for key in ("epochs", "width", "device", "checkpoint_selection"):
        if getattr(args, key) is not None:
            c[key] = getattr(args, key)
    # Paths in the config file are relative to the config file itself.
    for key in ("dataset", "run_dir"):
        value = getattr(args, key)
        path = value.resolve() if value is not None else (args.config.resolve().parent / c[key]).resolve()
        c[key] = str(path)

    if c["checkpoint_selection"] not in ("fixed", "threshold_sweep"):
        raise ValueError("Invalid checkpoint_selection")
    if min(c["epochs"], c["batch_size"], c["patience"], c["cpu_threads"]) < 1:
        raise ValueError("Epochs, batch, patience and CPU threads must be positive")
    if c["width"] < 4 or c["width"] % 4 or c["learning_rate"] <= 0 or c["weight_decay"] < 0:
        raise ValueError("Invalid model/optimizer setting")
    if len(c["foreground_weights"]) != 2 or any(w < 0 for w in c["foreground_weights"]):
        raise ValueError("Need two nonnegative foreground weights")
    if not 0 < c["selection_threshold"] <= 1 or any(not 0 < t <= 1 for t in c["threshold_sweep"]):
        raise ValueError("Thresholds must be in (0,1]")
    if c["match_radius"] <= 0 or c["min_peak_distance"] < 0:
        raise ValueError("Invalid point matching settings")
    return args, c


# --------------------------------------------------------------------------
# Scoring predicted heatmaps against the labelled points
# --------------------------------------------------------------------------
def score_maps(maps, dataset, threshold, spacing, radius):
    """Precision / recall / F1 per channel at one peak threshold (crop pixels)."""
    result = {}
    for channel, name in enumerate(CHANNELS):
        tp = fp = fn = reviewed = 0
        errors = []
        for heatmaps, record in zip(maps, dataset.records):
            if not record["channel_reviewed"][channel]:
                continue
            reviewed += 1
            peaks = find_peaks(valid_heatmap(heatmaps[channel], record), threshold, spacing)
            a, b, c, dist = match_points(peaks, record["points_xy"][channel], radius)
            tp, fp, fn = tp + a, fp + b, fn + c
            errors.extend(dist)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        result[name] = {
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "tp": tp, "fp": fp, "fn": fn, "reviewed_crops": reviewed,
            "mean_error_crop_px": float(np.mean(errors)) if errors else None,
            "p95_error_crop_px": float(np.percentile(errors, 95)) if errors else None,
        }
    result["macro_f1"] = sum(result[c]["f1"] for c in CHANNELS) / 2
    return result


def best_thresholds(sweep):
    """For each channel: highest F1, ties broken by precision, then the higher threshold."""
    return {name: max(sweep, key=lambda t: (sweep[t][name]["f1"], sweep[t][name]["precision"], t))
            for name in CHANNELS}


def add_selection_metrics(metrics, maps, dataset, c):
    """Add the score used to choose the best epoch (see checkpoint_selection)."""
    if c.get("checkpoint_selection", "fixed") == "fixed":
        thresholds = {name: c["selection_threshold"] for name in CHANNELS}
        selected = {name: metrics[name] for name in CHANNELS}
    else:
        sweep = {t: score_maps(maps, dataset, t, c["min_peak_distance"], c["match_radius"])
                 for t in c["threshold_sweep"]}
        thresholds = best_thresholds(sweep)
        selected = {name: sweep[thresholds[name]][name] for name in CHANNELS}
    metrics["selection_thresholds"] = thresholds
    metrics["selection_metrics"] = selected
    metrics["selection_macro_f1"] = sum(selected[name]["f1"] for name in CHANNELS) / 2
    return metrics


@torch.inference_mode()
def evaluate(model, loader, dataset, device, c):
    """Validation loss, predicted heatmaps and fixed-threshold scores."""
    model.eval()
    maps = []
    numerator, denominator = np.zeros(2), np.zeros(2)
    weights = torch.tensor(c["foreground_weights"])[None, :, None, None]
    for images, targets, known, _ in loader:
        prediction = model(images.to(device)).sigmoid().cpu()
        pairs = ((prediction - targets).square() * (1 + weights * targets)).mean((-2, -1))
        numerator += (pairs * known).sum(0).numpy()
        denominator += known.sum(0).numpy()
        maps.extend(prediction.numpy())
    loss = float(np.mean(numerator[denominator > 0] / denominator[denominator > 0]))
    metrics = score_maps(maps, dataset, c["selection_threshold"], c["min_peak_distance"], c["match_radius"])
    return loss, maps, metrics


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_checkpoint(path, model, optimizer, c, progress, history, digest, device):
    """Everything needed to use the model, or to resume training exactly."""
    np_state = np.random.get_state()
    state = {
        "schema_version": 2, "architecture": "TipUNet", "target_channels": CHANNELS,
        "width": c["width"],
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(), "config": c,
        "epoch": progress["epoch"],
        "best_macro_f1": progress["best"], "best_selection_macro_f1": progress["best"],
        "best_val_loss": progress["best_loss"], "best_epoch": progress["best_epoch"],
        "stale_epochs": progress["stale"], "history": history,
        "dataset_manifest_sha256": digest,
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "numpy_rng": [np_state[0], np_state[1].tolist(), *np_state[2:]],
    }
    if device.type == "mps":
        state["mps_rng"] = torch.mps.get_rng_state()
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(".tmp")   # write then rename, so a crash never leaves half a file
    torch.save(state, temporary)
    temporary.replace(path)


def save_outputs(folder, history, maps, dataset, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Training curves.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="validation")
    axes[0].set(title="Heatmap loss", xlabel="Epoch")
    axes[0].legend()
    for name in CHANNELS:
        axes[1].plot(epochs, [r["metrics"].get("selection_metrics", r["metrics"])[name]["f1"]
                              for r in history], label=name)
    title = ("Validation F1 (per-epoch tuned thresholds)" if c.get("checkpoint_selection") == "threshold_sweep"
             else f"Validation F1 at threshold {c['selection_threshold']}")
    axes[1].set(title=title, xlabel="Epoch", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(folder / "results.png", dpi=150)
    plt.close(fig)

    # Threshold sweep for the best checkpoint -> suggested thresholds.
    sweep = {t: score_maps(maps, dataset, t, c["min_peak_distance"], c["match_radius"])
             for t in c["threshold_sweep"]}
    (folder / "threshold_sweep.json").write_text(json.dumps({str(t): v for t, v in sweep.items()}, indent=2))
    selected = best_thresholds(sweep)
    (folder / "suggested_thresholds.json").write_text(json.dumps({
        "thresholds": selected,
        "method": "Validation F1, then precision, then higher threshold; not test-set results",
        "match_radius_crop_px": c["match_radius"]}, indent=2))

    # Per-crop predictions, plus preview pictures for the first few crops.
    prediction_folder = folder / "validation_predictions"
    prediction_folder.mkdir(exist_ok=True)
    observations = []
    for i, (heatmaps, record) in enumerate(zip(maps, dataset.records)):
        points = {name: find_peaks(valid_heatmap(heatmaps[j], record), selected[name], c["min_peak_distance"])
                  for j, name in enumerate(CHANNELS)}
        observations.append({"id": record["id"], "channel_reviewed": record["channel_reviewed"],
                             "predicted_peaks_crop_xy_score": points,
                             "target_points_crop_xy": record["points_xy"]})
        if i >= c["max_preview_images"]:
            continue
        image = dataset[i][0].permute(1, 2, 0).numpy()
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for j, name in enumerate(CHANNELS):
            axes[j, 0].imshow(image)
            axes[j, 0].set_title(name + (" points" if record["channel_reviewed"][j] else " UNREVIEWED"))
            if record["points_xy"][j]:
                x, y = np.array(record["points_xy"][j]).T
                axes[j, 0].scatter(x, y, c="yellow", marker="+")
            if points[name]:
                x, y, _ = np.array(points[name]).T
                axes[j, 0].scatter(x, y, facecolors="none", edgecolors="cyan")
            target = np.load(dataset.root / record["heatmap"], allow_pickle=False)[j]
            axes[j, 1].imshow(target, cmap="hot", vmin=0, vmax=1)
            axes[j, 1].set_title("Annotated target")
            axes[j, 2].imshow(heatmaps[j], cmap="hot", vmin=0, vmax=1)
            axes[j, 2].set_title("Predicted heatmap")
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(record["id"] + " | yellow=annotation, cyan=prediction")
        fig.tight_layout()
        fig.savefig(prediction_folder / (record["id"] + ".png"), dpi=120)
        plt.close(fig)
    (folder / "validation_points.json").write_text(json.dumps(observations, indent=2))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def pick_device(choice):
    if choice == "auto":
        choice = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(choice)


def resume_from(path, model, optimizer, c, digest, folder, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["target_channels"] != CHANNELS or checkpoint["dataset_manifest_sha256"] != digest:
        raise ValueError("Resume checkpoint dataset/channels differ")
    for key in c:
        old = checkpoint["config"].get(key, "fixed" if key == "checkpoint_selection" else None)
        if key not in RESUME_MAY_CHANGE and old != c[key]:
            raise ValueError(f"Resume setting changed: {key}")
    if path.resolve().parent != folder.resolve():
        raise ValueError("Resume into the original run_dir to preserve history/checkpoints")
    if not (folder / "best.pt").exists():
        raise ValueError("Original best.pt is required when resuming")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)
    torch.set_rng_state(checkpoint["torch_rng"])
    random.setstate(checkpoint["python_rng"])
    rng = checkpoint["numpy_rng"]
    np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), *rng[2:]))
    if device.type == "mps" and "mps_rng" in checkpoint:
        torch.mps.set_rng_state(checkpoint["mps_rng"])
    if device.type == "cuda" and "cuda_rng" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    progress = {"epoch": checkpoint["epoch"], "best": checkpoint["best_macro_f1"],
                "best_loss": checkpoint["best_val_loss"], "best_epoch": checkpoint["best_epoch"],
                "stale": checkpoint["stale_epochs"]}
    return checkpoint["history"], progress


def main():
    args, c = configure()
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    torch.set_num_threads(c["cpu_threads"])
    device = pick_device(c["device"])

    train = TipDataset(c["dataset"], "train", c["augment"])
    val = TipDataset(c["dataset"], "val")
    for split, dataset in [("train", train), ("val", val)]:
        for j, name in enumerate(CHANNELS):
            if not any(r["channel_reviewed"][j] and r["points_xy"][j] for r in dataset.records):
                raise ValueError(f"{split} has no reviewed positive {name} examples")
    for key in ("image_size", "sigma", "crop_margin"):   # recorded for reference
        c[key] = train.manifest[key]
    digest = hashlib.sha256((Path(c["dataset"]) / "manifest.json").read_bytes()).hexdigest()

    folder = Path(c["run_dir"])
    model = TipUNet(c["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    history = []
    progress = {"epoch": 0, "best": -1.0, "best_loss": float("inf"), "best_epoch": 0, "stale": 0}
    if args.resume:
        history, progress = resume_from(args.resume, model, optimizer, c, digest, folder, device)
    else:
        if folder.exists():
            raise FileExistsError(f"Choose a new run_dir: {folder}")
        folder.mkdir(parents=True)
    start = progress["epoch"] + 1
    if c["epochs"] < start:
        raise ValueError("Epoch limit must exceed checkpoint epoch")

    # num_workers=0 keeps this simple to run in PyCharm on macOS.
    train_loader = DataLoader(train, batch_size=c["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=c["batch_size"], shuffle=False, num_workers=0)

    # Record exactly what produced this run.
    info = {"config": c, "target_channels": CHANNELS, "device_used": str(device),
            "torch": torch.__version__, "python": platform.python_version(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "manifest_sha256": digest, "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": {}}
    source_folder = folder / "source"
    source_folder.mkdir(exist_ok=True)
    for source in SOURCE_FILES:
        info["source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        destination = source_folder / source.name
        if not destination.exists():
            shutil.copy2(source, destination)
        elif destination.read_bytes() != source.read_bytes():
            print(f"Note: current {source.name} differs from the run's source snapshot", flush=True)
    (folder / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)

    try:
        for epoch in range(start, c["epochs"] + 1):
            tick = time.perf_counter()
            # 1. Train on every crop once.
            model.train()
            total, count = 0.0, 0
            for images, targets, known, _ in train_loader:
                images, targets, known = images.to(device), targets.to(device), known.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = sparse_loss(model(images), targets, known, c["foreground_weights"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(images)
                count += len(images)
            # 2-3. Score on validation.
            val_loss, maps, metrics = evaluate(model, val_loader, val, device, c)
            if not np.isfinite(val_loss):
                raise FloatingPointError("Nonfinite validation loss")
            metrics = add_selection_metrics(metrics, maps, val, c)
            row = {"epoch": epoch, "train_loss": total / count, "val_loss": val_loss,
                   "metrics": metrics, "seconds": time.perf_counter() - tick}
            history.append(row)
            # 4. Keep the best epoch (validation loss breaks exact ties).
            score = metrics["selection_macro_f1"]
            improved = (score > progress["best"] + 1e-8 or
                        (abs(score - progress["best"]) <= 1e-8 and val_loss < progress["best_loss"] - 1e-8))
            progress["epoch"] = epoch
            if improved:
                progress.update(best=score, best_loss=val_loss, best_epoch=epoch, stale=0)
            else:
                progress["stale"] += 1
            save_checkpoint(folder / "last.pt", model, optimizer, c, progress, history, digest, device)
            if improved:
                save_checkpoint(folder / "best.pt", model, optimizer, c, progress, history, digest, device)
            (folder / "history.json").write_text(json.dumps(history, indent=2))
            sel, thr = metrics["selection_metrics"], metrics["selection_thresholds"]
            print(f"Epoch {epoch}: train={row['train_loss']:.5f}, val={val_loss:.5f}, "
                  f"anther F1={sel['anther_tip']['f1']:.3f}@{thr['anther_tip']:.2f}, "
                  f"stigma F1={sel['stigma_tip']['f1']:.3f}@{thr['stigma_tip']:.2f}, "
                  f"best={progress['best_epoch']}", flush=True)
            # 5. Early stopping.
            if progress["stale"] >= c["patience"]:
                print("Early stopping: selection macro F1 stopped improving")
                break
    except KeyboardInterrupt:
        print("Interrupted; last.pt is the last COMPLETE epoch.", flush=True)

    if not (folder / "best.pt").exists():
        return
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    _, maps, metrics = evaluate(model, val_loader, val, device, c)
    metrics = add_selection_metrics(metrics, maps, val, c)
    save_outputs(folder, history, maps, val, c)
    (folder / "best_metrics.json").write_text(json.dumps(
        {"epoch": checkpoint["epoch"], "selection_threshold": c["selection_threshold"], **metrics}, indent=2))
    print("Saved:", folder, flush=True)


if __name__ == "__main__":
    main()
