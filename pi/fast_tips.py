"""Faster ways to run the two-channel tip U-Net on the Pi: ONNX Runtime or NCNN.

Used by cascade_runtime.py when --tip-model points at a .onnx or .ncnn.param
file instead of tips.pt. The exported files come from pi/export_tip_model.py.
This file itself needs only numpy + OpenCV (+ onnxruntime or ncnn).

Channel order is fixed: 0 = anther_tip, 1 = stigma_tip.

    model = load_fast_tip_model("pi/models/tips_w16_256.onnx", threads=3)        # ONNX Runtime
    model = load_fast_tip_model("pi/models/tips_w16_256.ncnn.param", threads=3)  # NCNN
    heatmaps = model.predict_batch(crops)   # crops: list of 256x256 RGB (PIL or uint8 HxWx3)
    # heatmaps: float32 array, shape (N, 2, 256, 256), values 0..1 (already sigmoid)

`predict_batch` returns what the PyTorch model gives after `.sigmoid()`
(checked on all 47 validation crops: identical tip points), so it replaces
Cascade.run_tip_model one-for-one.

Speed options (all keep the 256x256 crops the rest of the code expects):
  * all crops of a frame go through the network in ONE call (batching)
  * input_size < 256 shrinks the crops before the network and stretches the
    heatmaps back to 256 afterwards (fewer pixels = faster, slightly less accurate;
    export_tip_model.py prints the accuracy at each size)
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Pre/post-processing (numpy + OpenCV only)
# --------------------------------------------------------------------------- #
def _cv2():
    # Imported lazily so this file can be imported on a machine without OpenCV.
    import cv2
    return cv2


def to_uint8_batch(crops):
    """List of PIL images or HxWx3 uint8 RGB arrays -> (N, H, W, 3) uint8."""
    return np.stack([np.asarray(c.convert("RGB") if hasattr(c, "convert") else c, dtype=np.uint8)
                     for c in crops])


def resize_batch(batch_uint8, size):
    """(N, 256, 256, 3) uint8 RGB -> (N, 3, size, size) float32 in 0..1 (network input)."""
    if batch_uint8.shape[1] != size:
        cv2 = _cv2()
        batch_uint8 = np.stack([cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
                                for img in batch_uint8])
    return np.ascontiguousarray(batch_uint8.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def upsample_heatmaps(heat, size=256):
    """(N, C, h, w) -> (N, C, size, size) with bilinear interpolation."""
    if heat.shape[-1] == size:
        return heat
    cv2 = _cv2()
    n, c, _, _ = heat.shape
    out = np.empty((n, c, size, size), dtype=np.float32)
    for i in range(n):
        # cv2 works on HxWxC, so move channels last and back.
        out[i] = cv2.resize(heat[i].transpose(1, 2, 0), (size, size),
                            interpolation=cv2.INTER_LINEAR).reshape(size, size, c).transpose(2, 0, 1)
    return out


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class TipModelONNX:
    def __init__(self, path, threads=3, input_size=256):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # By default ONNX Runtime's threads keep spinning after a run, which
        # steals CPU from YOLO on the Pi's 4 cores. Let them sleep instead.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_size = input_size
        self.path = str(path)

    def predict_batch(self, crops):
        """crops: list of 256x256 RGB crops -> (N, 2, 256, 256) float32 sigmoid heatmaps."""
        if len(crops) == 0:
            return np.zeros((0, 2, 256, 256), np.float32)
        x = resize_batch(to_uint8_batch(crops), self.input_size)
        logits = self.session.run(None, {"crops": x})[0]
        heat = 1.0 / (1.0 + np.exp(-logits))
        return upsample_heatmaps(heat.astype(np.float32), 256)

    __call__ = predict_batch


class TipModelNCNN:
    """Same interface as TipModelONNX, using Tencent NCNN (what Ultralytics uses for
    YOLO on the Pi). Needs tips_w16_256.ncnn.param and .ncnn.bin side by side.
    NCNN takes one crop per call, so a batch is a short loop."""
    def __init__(self, param_path, threads=3, input_size=256, fp16=True):
        import ncnn
        self.ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_fp16_packed = fp16
        self.net.opt.use_fp16_storage = fp16
        self.net.opt.use_fp16_arithmetic = False   # fp16 math can shift peaks; storage only
        param_path = str(param_path)
        if self.net.load_param(param_path) or self.net.load_model(param_path.replace(".param", ".bin")):
            raise RuntimeError(f"Could not load NCNN model {param_path}")
        self.input_size = input_size
        self.path = param_path

    def predict_batch(self, crops):
        if len(crops) == 0:
            return np.zeros((0, 2, 256, 256), np.float32)
        x = resize_batch(to_uint8_batch(crops), self.input_size)
        outputs = []
        for chw in x:
            with self.net.create_extractor() as ex:
                ex.input("in0", self.ncnn.Mat(np.ascontiguousarray(chw)).clone())
                _, out = ex.extract("out0")
                outputs.append(np.array(out))
        heat = 1.0 / (1.0 + np.exp(-np.stack(outputs)))
        return upsample_heatmaps(heat.astype(np.float32), 256)

    __call__ = predict_batch


def load_fast_tip_model(path, threads=3, input_size=256):
    """Pick the backend from the file name: *.onnx -> ONNX Runtime, *.param -> NCNN."""
    path = str(path)
    if path.endswith(".onnx"):
        return TipModelONNX(path, threads, input_size)
    if path.endswith(".param"):
        return TipModelNCNN(path, threads, input_size)
    raise ValueError(f"Unknown tip model format: {path} (expected .onnx or .ncnn.param)")


# --------------------------------------------------------------------------- #
# Running the tip model less often, or beside YOLO instead of after it
# --------------------------------------------------------------------------- #
class TipScheduler:
    """Decides WHEN the tip model runs, so YOLO doesn't have to wait for it.

    every=1, background=False  -> original behaviour: tips on every frame.
    every=N                    -> tips on every Nth frame; the frames in between
                                  reuse the last tip result (YOLO still runs on all).
    background=True            -> tips run in a worker thread. Each frame hands the
                                  newest crops to the worker if it is free, and
                                  shows the newest FINISHED result. The preview
                                  keeps YOLO's frame rate; tips lag by roughly one
                                  tip-model run (reported as tip_age_frames).

    `context` is whatever the caller needs to turn heatmaps back into frame
    pixels (crop geometry, flower ids). It travels with the heatmaps so the
    points are always mapped with the geometry of the crops they came from.
    """
    def __init__(self, model, every=1, background=False):
        import threading
        self.model, self.every, self.background = model, max(1, int(every)), background
        self.latest = None            # (frame_index, heatmaps, context, ms)
        self.count = 0
        if background:
            self._lock = threading.Lock()
            self._job = None
            self._wake = threading.Event()
            self._stop = False
            self._busy = False
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def _run(self, frame_index, crops, context):
        import time
        start = time.perf_counter()
        heat = self.model.predict_batch(crops)
        return frame_index, heat, context, (time.perf_counter() - start) * 1000

    def _worker(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._stop:
                return
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            result = self._run(*job)
            with self._lock:
                self.latest = result
                self._busy = False

    def submit(self, frame_index, crops, context):
        """Offer this frame's crops. Returns the newest available result
        (frame_index, heatmaps, context, model_ms) or None if there is none yet."""
        self.count += 1
        if not self.background:
            if (self.count - 1) % self.every == 0:
                self.latest = self._run(frame_index, crops, context)
            return self.latest
        with self._lock:
            if not self._busy and (self.count - 1) % self.every == 0:
                self._busy = True
                self._job = (frame_index, list(crops), context)
                self._wake.set()
            return self.latest

    def close(self):
        if self.background:
            self._stop = True
            self._wake.set()
            self._thread.join(timeout=2)
