"""Copy the chosen weights into pi/models/ (run this on the Mac).

    python pi/export_models.py            # copies lily.pt + tips.pt, writes model_manifest.json
    python pi/export_models.py --ncnn     # also exports YOLO to NCNN (faster on the Pi CPU)

Then copy the folder to the Pi, e.g.
    rsync -av pi/models/ pi@<pi-address>:~/LilyCascade/pi/models/
Weights are never committed to git (see .gitignore).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find lilycascade/

from lilycascade import settings as S

MODELS = Path(__file__).resolve().parent / "models"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lily-weights", type=Path, default=S.LILY_WEIGHTS)
    parser.add_argument("--tip-weights", type=Path, default=S.TIP_WEIGHTS)
    parser.add_argument("--ncnn", action="store_true", help="Also export lily.pt to NCNN")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    shutil.copy2(args.lily_weights, MODELS / "lily.pt")
    shutil.copy2(args.tip_weights, MODELS / "tips.pt")
    if args.ncnn:
        from ultralytics import YOLO
        YOLO(MODELS / "lily.pt").export(format="ncnn", imgsz=S.LILY_IMAGE_SIZE, device="cpu")
    manifest = {
        "lily_source": str(args.lily_weights),
        "tip_source": str(args.tip_weights),
        "defaults": {"lily_image_size": S.LILY_IMAGE_SIZE, "lily_confidence": S.LILY_CONFIDENCE,
                     "tip_thresholds": S.TIP_THRESHOLDS, "crop_margin": S.CROP_MARGIN},
        "files": {name: sha256(MODELS / name) for name in ("lily.pt", "tips.pt")},
    }
    (MODELS / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print("Copy", MODELS, "to the Pi next to live_cascade.py.")


if __name__ == "__main__":
    main()
