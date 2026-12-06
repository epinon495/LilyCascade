"""The cascade as used on the Pi: one camera frame in, lilies + tips out.

Camera and web-preview code live in live_cascade.py; this file only does
the machine learning, so it can also be run on a single photo on the Mac.
Crop geometry, the network and the peak finder are imported from
lilycascade/ so the Pi runs exactly the code that was evaluated.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find lilycascade/

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from lilycascade import settings as S
from lilycascade.crops import heatmap_to_points, prepare_crop
from lilycascade.tip_model import load_tip_model

from fast_tips import TipScheduler, load_fast_tip_model

# BGR colours for OpenCV drawing.
LILY_COLOR = (255, 160, 0)        # blue
SKIPPED_COLOR = (140, 140, 140)   # gray
TIP_COLORS = {"anther_tip": (0, 255, 255),    # yellow
              "stigma_tip": (255, 200, 0)}    # light blue
TIP_SHORT = {"anther_tip": "A", "stigma_tip": "S"}


class Cascade:
    def __init__(self, lily_model, tip_model, lily_confidence=S.LILY_CONFIDENCE,
                 anther_threshold=S.TIP_THRESHOLDS["anther_tip"],
                 stigma_threshold=S.TIP_THRESHOLDS["stigma_tip"],
                 image_size=S.LILY_IMAGE_SIZE, crop_margin=S.CROP_MARGIN,
                 max_flowers=3, threads=3, tip_every=1, tip_background=False,
                 tip_input_size=S.CROP_SIZE, tip_threads=None):
        """tip_model: tips.pt (PyTorch), *.onnx (ONNX Runtime) or *.ncnn.param (NCNN).

        Speed options for the tip network (see pi/README.md, "Making it faster"):
          tip_every       run it on every Nth frame only; frames in between
                          show the last tips (YOLO still runs on every frame)
          tip_background  run it in a second thread so YOLO never waits for it
          tip_input_size  shrink crops to this size before the network
                          (ONNX/NCNN only; 256 = no change)
          tip_threads     CPU threads for the tip network (default: threads)
        """
        for path in (Path(lily_model), Path(tip_model)):
            if not path.exists():
                raise FileNotFoundError(path)
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        # Stage 1. A .pt file or an exported *_ncnn_model folder both work here.
        self.detector = YOLO(str(lily_model), task="detect")
        # Stage 2. The backend is chosen from the file name.
        tip_threads = tip_threads or threads
        self.tip_backend = "pytorch"
        if str(tip_model).endswith((".onnx", ".param")):
            self.fast_tip_model = load_fast_tip_model(tip_model, tip_threads, tip_input_size)
            self.tip_backend = "ncnn" if str(tip_model).endswith(".param") else "onnx"
            self.checkpoint_epoch = None
        else:
            if tip_input_size != S.CROP_SIZE:
                raise ValueError("--tip-input-size needs an .onnx or .ncnn.param tip model")
            self.tip_model, checkpoint = load_tip_model(tip_model)
            self.checkpoint_epoch = checkpoint.get("epoch")
        self.scheduler = TipScheduler(self, every=tip_every, background=tip_background)
        self.frame_index = 0
        self.lily_confidence = lily_confidence
        self.thresholds = {"anther_tip": anther_threshold, "stigma_tip": stigma_threshold}
        self.image_size = image_size
        self.crop_margin = crop_margin
        self.max_flowers = max_flowers

    @torch.inference_mode()
    def run_tip_model(self, crops):
        """List of 256 x 256 RGB PIL crops -> numpy array N x 2 x 256 x 256 in [0, 1].

        All crops of a frame go through the network as one batch. This is the
        only place the U-Net is called.
        """
        if not crops:
            return np.zeros((0, 2, S.CROP_SIZE, S.CROP_SIZE), dtype=np.float32)
        if self.tip_backend != "pytorch":
            return self.fast_tip_model.predict_batch(crops)
        batch = np.stack([np.asarray(c, dtype=np.float32) / 255.0 for c in crops])
        tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2).copy())
        return self.tip_model(tensor).sigmoid().numpy()

    # TipScheduler calls model.predict_batch(crops).
    predict_batch = run_tip_model

    def close(self):
        self.scheduler.close()

    def process(self, bgr):
        """Return (annotated copy of the frame, dict of observations).

        Lily boxes are pixel coordinates in THIS frame. Tip points are pixel
        coordinates in the frame the tip network last ran on: the same frame
        by default, or up to a few frames older with tip_every > 1 or
        tip_background (reported as tip_age_frames). There is no tracking,
        distance estimate or flight command here.
        """
        start = time.monotonic()
        frame_index = self.frame_index
        self.frame_index += 1
        # Same predict() settings as evaluate/evaluate_cascade.py, so the Pi
        # sees exactly the boxes that were scored. (An earlier version passed
        # rect=False, which shifts boxes slightly and changes the crops.)
        result = self.detector.predict(source=bgr, imgsz=self.image_size,
                                       conf=self.lily_confidence, device="cpu",
                                       max_det=50, verbose=False)[0]
        detection_ms = (time.monotonic() - start) * 1000
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()

        # Only the most confident `max_flowers` lilies get the (slower) tip CNN.
        order = sorted(range(len(boxes)), key=lambda i: -scores[i])
        selected = order[:self.max_flowers] if self.max_flowers else order
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        prepared = [prepare_crop(rgb, boxes[i], self.crop_margin) for i in selected]
        # The scheduler runs the tip network now, later, or not at all for this
        # frame (see __init__), and hands back the newest finished result
        # together with the boxes/geometry of the frame it was computed on.
        context = {"selected": selected, "boxes": boxes, "scores": scores,
                   "geometry": [geometry for _, geometry in prepared]}
        tip_result = self.scheduler.submit(frame_index, [crop for crop, _ in prepared], context)

        annotated = bgr.copy()
        for index in order:
            x0, y0, x1, y1 = map(round, boxes[index])
            processed = index in selected
            color = LILY_COLOR if processed else SKIPPED_COLOR
            cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)
            label = f"F{index} {scores[index]:.2f}" + ("" if processed else " skipped")
            cv2.putText(annotated, label, (x0, max(18, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        flowers = []
        tip_ms, tip_age = None, None
        if tip_result is not None:
            tip_frame, heatmaps, tip_context, tip_ms = tip_result
            tip_age = frame_index - tip_frame
            for slot, index in enumerate(tip_context["selected"]):
                geometry = tip_context["geometry"][slot]
                tips = {}
                for channel, name in enumerate(S.TIP_CHANNELS):
                    points = heatmap_to_points(heatmaps[slot, channel], geometry,
                                               self.thresholds[name], index)
                    tips[name] = [{"point_number": n, "xy": p["xy"], "score": p["score"]}
                                  for n, p in enumerate(points, 1)]
                    for p in tips[name]:
                        center = (round(p["xy"][0]), round(p["xy"][1]))
                        cv2.circle(annotated, center, 5, TIP_COLORS[name], 2)
                        cv2.putText(annotated, f"{TIP_SHORT[name]}{index}:{p['point_number']}",
                                    (center[0] + 5, center[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, TIP_COLORS[name], 1, cv2.LINE_AA)
                flowers.append({"flower_number": index, "lily_score": tip_context["scores"][index],
                                "box_xyxy": tip_context["boxes"][index], "geometry": geometry,
                                "anther_tips": tips["anther_tip"], "stigma_tips": tips["stigma_tip"]})

        total_ms = (time.monotonic() - start) * 1000
        return annotated, {
            "frame_wh": [bgr.shape[1], bgr.shape[0]],
            "detected_flowers": len(boxes), "processed_flowers": len(flowers),
            "skipped_flowers": max(0, len(boxes) - len(selected)),
            "anther_tips": sum(len(f["anther_tips"]) for f in flowers),
            "stigma_tips": sum(len(f["stigma_tips"]) for f in flowers),
            "candidate_tips": sum(len(f["anther_tips"]) + len(f["stigma_tips"]) for f in flowers),
            "detection_ms": detection_ms,
            # Time of the tip-network run whose result is shown (it may have run
            # on an earlier frame or in the background thread).
            "tip_model_ms": tip_ms, "tip_backend": self.tip_backend,
            "tip_age_frames": tip_age,
            "cascade_ms": total_ms, "flowers": flowers, "tracking_enabled": False,
        }
