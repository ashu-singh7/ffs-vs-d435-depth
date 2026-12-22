"""Stage 2 - YOLO segmentation wrapper and pixel-exact mask rasterization."""

import cv2
import numpy as np
from ultralytics import YOLO

from .config import Config


class Detector:
    """Wraps a YOLO segmentation model and yields per-object boolean masks."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = YOLO(cfg.model_path)
        if getattr(self.model, "task", None) != "segment":
            raise SystemExit(
                f"[yolo] model task is '{self.model.task}', but this pipeline needs "
                f"a segmentation (-seg) model to produce masks."
            )

    def predict(self, color_rgb):
        """Run inference on an RGB frame. Returns the first ultralytics Result."""
        color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)
        kwargs = {"conf": self.cfg.conf, "verbose": False}
        if self.cfg.imgsz:
            kwargs["imgsz"] = self.cfg.imgsz
        return self.model.predict(color_bgr, **kwargs)[0]

    def masks_to_full_res(self, result, width, height):
        """
        Return (detection_index, boolean mask) pairs aligned pixel-exact to (width, height).

        YOLO's `masks.data` lives at the padded/letterboxed model resolution; a
        plain resize would distort by the letterbox aspect ratio and shift the
        mask off the depth pixels. `masks.xy` gives polygons already rescaled to
        the ORIGINAL image coordinates, so we rasterize those -> exact alignment.
        The index matches result.boxes, for the class and confidence.
        """
        if result.masks is None:
            return []  # no masks detected

        out = []
        for i, polygon in enumerate(result.masks.xy):   # each: (K, 2) float xy in frame coords
            if polygon is None or len(polygon) < 3:
                continue
            canvas = np.zeros((height, width), dtype=np.uint8)
            pts = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(canvas, [pts], 1)
            out.append((i, canvas.astype(bool)))
        return out

    @staticmethod
    def describe(result, index):
        """Return (class name, confidence) of detection `index`."""
        cls_id = int(result.boxes.cls[index])
        return result.names[cls_id], float(result.boxes.conf[index])
