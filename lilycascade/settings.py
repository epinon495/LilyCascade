"""The agreed settings for the current best cascade, in one place.

Change a value here and every evaluation script and the Pi defaults follow.
"""
from pathlib import Path

# The LilyCascade folder (the parent of this lilycascade/ package).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"
RUNS = PROJECT_ROOT / "runs"

# ---- Stage 1: YOLO26n finds whole lilies ----
LILY_RUN = "lily_n416_baseline"
LILY_WEIGHTS = RUNS / LILY_RUN / "weights" / "best.pt"
LILY_IMAGE_SIZE = 416      # YOLO input size the model was trained at
LILY_CONFIDENCE = 0.60     # boxes below this score are ignored

# ---- Stage 2: two-channel TinyUNet finds anther and stigma tips ----
TIP_RUN = "tips_w16_256_calibrated_v1"
TIP_WEIGHTS = RUNS / TIP_RUN / "best.pt"
TIP_CHANNELS = ("anther_tip", "stigma_tip")   # channel 0, channel 1
TIP_THRESHOLDS = {"anther_tip": 0.70, "stigma_tip": 0.60}  # chosen on validation

# ---- How a lily box becomes a CNN input ----
CROP_SIZE = 256            # every crop is resized/padded to 256 x 256
CROP_MARGIN = 0.10         # grow each box by 10% of its width/height per side
PAD_COLOR = (114, 114, 114)

# ---- Turning a heatmap into points, and scoring them ----
MIN_PEAK_DISTANCE = 4      # two peaks closer than this (crop px) count once
MATCH_RADIUS = 6.0         # a prediction within 6 crop px of a label is correct
