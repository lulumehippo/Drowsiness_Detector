"""Runtime configuration for the Drowsiness and Distraction Detector.

Two profiles are exposed:

* ``RuntimeConfig.default()`` - tuned for a laptop / desktop with a
  fast CPU and a webcam at 640x480. YOLO runs every frame at imgsz=480.

* ``RuntimeConfig.jetson()`` - tuned for the Jetson Nano. YOLO runs
  every 5 frames at imgsz=320, the holographic grid is disabled by
  default, and the HUD draws fewer dashed segments. With a JetPack-
  matched PyTorch wheel (and optionally a TensorRT-exported engine
  for yolov8n) this lands at ~15-22 FPS instead of single-digit.

Pick the profile from the CLI with ``--profile jetson`` or
``--profile default``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"


@dataclass(frozen=True)
class FaceThresholds:
    """Geometric thresholds for the MediaPipe-driven detectors plus
    the YOLO-drowsy debounce window."""

    ear_closed: float = 0.22
    ear_consec_seconds: float = 1.0
    mar_yawn: float = 0.55
    yawn_consec_seconds: float = 1.0
    yaw_distract_deg: float = 25.0
    pitch_distract_deg: float = 22.0
    yolo_drowsy_consec_seconds: float = 0.8
    distract_consec_seconds: float = 1.0


@dataclass(frozen=True)
class AlertThresholds:
    """Per-event durations before a CRITICAL banner is raised."""

    drowsy_critical_seconds: float = 2.5
    distracted_critical_seconds: float = 2.5
    phone_critical_seconds: float = 2.0


@dataclass(frozen=True)
class YoloModels:
    """Paths to the YOLO weights and shared inference knobs.

    Both ``phone_weights`` and ``drowsy_weights`` may point at either a
    ``.pt`` (PyTorch) or a ``.engine`` (TensorRT) file. The runtime
    auto-detects the format via Ultralytics' loader.

    ``drowsy_weights`` is OPTIONAL. If the file is missing, the runtime
    falls back to the MediaPipe EAR rule only - it does not fail. Drop
    a fine-tuned ``best.pt`` (e.g. from ``scripts/train_yolo_drowsy.py``)
    or a TensorRT-exported ``best.engine`` into ``models/`` to enable
    the cross-check.
    """

    phone_weights: Path = MODELS_DIR / "yolov8n.pt"
    phone_class_ids: Tuple[int, ...] = (67,)  # COCO "cell phone"
    drowsy_weights: Path = MODELS_DIR / "best.pt"
    drowsy_class_ids: Tuple[int, ...] = (1,)  # class 1 = "drowsy" in our fine-tune
    confidence: float = 0.30
    drowsy_confidence: float = 0.40  # slightly stricter to keep false-positives down
    imgsz: int = 480


@dataclass(frozen=True)
class HudPalette:
    """Iron Man / Jarvis-inspired HUD colour palette (BGR for OpenCV)."""

    background_dim: Tuple[int, int, int] = (12, 8, 4)
    cyan: Tuple[int, int, int] = (255, 220, 80)
    cyan_soft: Tuple[int, int, int] = (220, 170, 40)
    gold: Tuple[int, int, int] = (40, 180, 240)
    gold_soft: Tuple[int, int, int] = (10, 120, 200)
    red_alert: Tuple[int, int, int] = (60, 60, 240)
    amber: Tuple[int, int, int] = (40, 180, 255)
    grid: Tuple[int, int, int] = (60, 40, 20)
    text: Tuple[int, int, int] = (255, 255, 255)
    text_dim: Tuple[int, int, int] = (180, 180, 180)


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level configuration object passed around the pipeline."""

    face: FaceThresholds = field(default_factory=FaceThresholds)
    alert: AlertThresholds = field(default_factory=AlertThresholds)
    yolo: YoloModels = field(default_factory=YoloModels)
    palette: HudPalette = field(default_factory=HudPalette)
    yolo_every_n_frames: int = 1
    target_fps: int = 20
    show_grid: bool = True
    lite_hud: bool = False
    profile_name: str = "default"

    @classmethod
    def default(cls) -> "RuntimeConfig":
        """Profile for a laptop / desktop webcam demo."""

        return cls(
            yolo=YoloModels(imgsz=480, confidence=0.30),
            yolo_every_n_frames=1,
            show_grid=True,
            lite_hud=False,
            profile_name="default",
        )

    @classmethod
    def jetson(cls) -> "RuntimeConfig":
        """Profile tuned for the Jetson Nano.

        Note on ``target_fps``: this is the fps written into the mp4
        header by the recorder, NOT a runtime cap on the pipeline.
        Measured end-to-end FPS on Maxwell Nano + TRT FP16 sits around
        9-10, so we pick 10 to make recordings play back at close to
        real-time speed instead of 1.5x sped-up.
        """

        return cls(
            yolo=YoloModels(imgsz=320, confidence=0.30),
            yolo_every_n_frames=5,
            target_fps=10,
            show_grid=False,
            lite_hud=True,
            profile_name="jetson",
        )


EVENT_LABELS: Dict[str, str] = {
    "drowsy": "DROWSY",
    "yawning": "YAWNING",
    "distracted": "DISTRACTED",
    "phone": "PHONE USE",
}
