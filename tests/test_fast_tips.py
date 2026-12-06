"""Checks for pi/fast_tips.py (the ONNX/NCNN tip backends and the scheduler).

    python -m unittest discover -s tests

The ONNX test exports an UNTRAINED TipUNet, so it checks the export and the
pre/post-processing, not accuracy (pi/export_tip_model.py checks accuracy).
It is skipped if onnxruntime is not installed.
"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pi"))

from fast_tips import TipScheduler  # noqa: E402


class CountingModel:
    def __init__(self):
        self.calls = 0

    def predict_batch(self, crops):
        self.calls += 1
        time.sleep(0.01)
        return np.zeros((len(crops), 2, 256, 256), np.float32)


class FastTipTests(unittest.TestCase):
    def test_every_frame_matches_old_behaviour(self):
        scheduler = TipScheduler(CountingModel(), every=1)
        frames = [scheduler.submit(i, [np.zeros((256, 256, 3), np.uint8)], i)[0] for i in range(5)]
        self.assertEqual(frames, [0, 1, 2, 3, 4])

    def test_every_third_frame_reuses_last_result(self):
        model = CountingModel()
        scheduler = TipScheduler(model, every=3)
        frames = [scheduler.submit(i, [], i)[0] for i in range(7)]
        self.assertEqual(frames, [0, 0, 0, 3, 3, 3, 6])
        self.assertEqual(model.calls, 3)

    def test_background_result_carries_its_own_frame_and_context(self):
        scheduler = TipScheduler(CountingModel(), background=True)
        try:
            results = []
            for i in range(20):
                results.append(scheduler.submit(i, [np.zeros((256, 256, 3), np.uint8)], {"frame": i}))
                time.sleep(0.005)
        finally:
            scheduler.close()
        finished = [r for r in results if r is not None]
        self.assertTrue(finished)
        for frame, heat, context, _ in finished:
            self.assertEqual(context["frame"], frame)   # geometry always matches its heatmaps
            self.assertEqual(heat.shape, (1, 2, 256, 256))

    def test_onnx_export_matches_pytorch(self):
        try:
            import onnxruntime  # noqa: F401
            import torch
        except ImportError:
            self.skipTest("onnxruntime not installed")
        from fast_tips import TipModelONNX
        from lilycascade.tip_model import TipUNet
        torch.manual_seed(0)
        model = TipUNet(width=8).eval()
        crops = np.random.default_rng(0).integers(0, 255, (2, 256, 256, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tips.onnx"
            torch.onnx.export(model, torch.zeros(1, 3, 256, 256), str(path), input_names=["crops"],
                              output_names=["logits"], dynamic_axes={"crops": {0: "batch"}},
                              opset_version=17, dynamo=False)
            fast = TipModelONNX(path, threads=1).predict_batch(list(crops))
        with torch.inference_mode():
            x = torch.from_numpy(crops.transpose(0, 3, 1, 2).astype(np.float32) / 255)
            reference = model(x).sigmoid().numpy()
        self.assertEqual(fast.shape, (2, 2, 256, 256))
        self.assertLess(float(np.abs(fast - reference).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
