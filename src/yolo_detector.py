"""YOLO-based detectors (phone + optional fine-tuned drowsy).

Wraps Ultralytics YOLO models. The weights file may be either a
``.pt`` (PyTorch) or a ``.engine`` (TensorRT) - Ultralytics' loader
auto-detects the format, so the same code path runs on a laptop and
on a Jetson Nano with TensorRT acceleration.

Two factories live in this module:

  * ``build_phone_detector(config)`` - mandatory; falls back to a
    "disabled" detector if the weights file is missing.
  * ``build_drowsy_detector(config)`` - optional; if the fine-tuned
    ``best.pt`` is not on disk the detector reports ``available=False``
    and the runtime falls back to the MediaPipe EAR rule only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except Exception:  # ImportError or CUDA mismatch on Jetson
    YOLO = None  # type: ignore[assignment]
    _ULTRALYTICS_AVAILABLE = False


@dataclass
class Detection:
    """A single YOLO detection in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    label: str


class YoloDetector:
    """Thin wrapper around a single Ultralytics YOLO model."""

    def __init__(
        self,
        weights_path: Path,
        target_class_ids: Iterable[int],
        label: str,
        confidence: float = 0.30,
        imgsz: int = 480,
    ) -> None:
        self.label = label
        self._target_ids = set(int(i) for i in target_class_ids)
        self._confidence = float(confidence)
        self._imgsz = int(imgsz)
        self._model: Optional["YOLO"] = None
        self._weights_path = Path(weights_path)
        self._available = False

        if not _ULTRALYTICS_AVAILABLE:
            print(f"[YOLO:{label}] ultralytics not installed - detector disabled")
            return
        if not self._weights_path.exists():
            print(f"[YOLO:{label}] weights not found at {self._weights_path} - detector disabled")
            return

        try:
            self._model = YOLO(str(self._weights_path))
            self._available = True
            kind = "engine" if self._weights_path.suffix.lower() == ".engine" else "pt"
            print(f"[YOLO:{label}] loaded {self._weights_path.name} ({kind})")
        except Exception as exc:
            print(f"[YOLO:{label}] failed to load weights: {exc}")

    @property
    def available(self) -> bool:
        return self._available

    def detect(self, frame_bgr: np.ndarray) -> Optional[List[Detection]]:
        if not self._available or self._model is None:
            return None

        results = self._model.predict(
            frame_bgr,
            conf=self._confidence,
            imgsz=self._imgsz,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
            if cls not in self._target_ids:
                continue
            detections.append(
                Detection(
                    x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                    confidence=float(conf), class_id=int(cls), label=self.label,
                )
            )
        return detections


def build_phone_detector(config) -> YoloDetector:
    """Construct the phone detector from a ``RuntimeConfig``."""

    return YoloDetector(
        weights_path=config.yolo.phone_weights,
        target_class_ids=config.yolo.phone_class_ids,
        label="phone",
        confidence=config.yolo.confidence,
        imgsz=config.yolo.imgsz,
    )


def build_drowsy_detector(config) -> YoloDetector:
    """Construct the fine-tuned drowsy detector from a ``RuntimeConfig``.

    Returns a YoloDetector whose ``available`` flag will be False if
    the weights file is not on disk. The Detector orchestrator checks
    that flag before consuming detections - missing weights just turn
    the YOLO-drowsy cross-check off, the MediaPipe EAR rule still
    runs.
    """

    return YoloDetector(
        weights_path=config.yolo.drowsy_weights,
        target_class_ids=config.yolo.drowsy_class_ids,
        label="drowsy_yolo",
        confidence=config.yolo.drowsy_confidence,
        imgsz=config.yolo.imgsz,
    )
