"""MediaPipe-driven face analysis: EAR, MAR, and head-pose estimation.

Supports two MediaPipe APIs:

  * Modern ``mediapipe.tasks.vision.FaceLandmarker`` (works on Python
    3.12+ and recent mediapipe wheels where ``mp.solutions`` was dropped)
  * Legacy ``mediapipe.solutions.face_mesh.FaceMesh`` (Python 3.10/3.11
    with mediapipe 0.10.x; this is what JetPack 4.x ships)

The class exposes a single ``analyze`` method that returns a
``FaceSignals`` dataclass so downstream logic does not need to care
about which API was used.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

LEFT_EYE_IDX: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)
MOUTH_IDX: Tuple[int, ...] = (13, 14, 78, 308)
POSE_IDX: Tuple[int, ...] = (1, 152, 226, 446, 57, 287)

_MODEL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, -330.0, -65.0],
        [-225.0, 170.0, -135.0],
        [225.0, 170.0, -135.0],
        [-150.0, -150.0, -125.0],
        [150.0, -150.0, -125.0],
    ],
    dtype=np.float64,
)

DEFAULT_TASK_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
)


@dataclass
class FaceSignals:
    """Per-frame facial signals consumed by the state machine."""

    detected: bool
    ear: float
    mar: float
    yaw: float
    pitch: float
    landmarks_px: Optional[List[Tuple[int, int]]]


def _euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _eye_aspect_ratio(points: Sequence[Tuple[int, int]]) -> float:
    vertical = _euclidean(points[1], points[5]) + _euclidean(points[2], points[4])
    horizontal = _euclidean(points[0], points[3])
    return vertical / (2.0 * horizontal) if horizontal > 0 else 0.0


def _mouth_aspect_ratio(points: Sequence[Tuple[int, int]]) -> float:
    vertical = _euclidean(points[0], points[1])
    horizontal = _euclidean(points[2], points[3])
    return vertical / horizontal if horizontal > 0 else 0.0


class FaceAnalyzer:
    """Wraps MediaPipe Face Mesh / FaceLandmarker."""

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 task_path: Optional[Path] = None) -> None:
        self._t0 = time.time()
        self._legacy = None
        self._tasks_landmarker = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            # Legacy API is faster on the Jetson Nano - prefer it when available.
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,  # iris refinement adds ~30% latency
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return

        task_file = Path(task_path) if task_path else DEFAULT_TASK_PATH
        if not task_file.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {task_file}.\n"
                "Run `python scripts/download_models.py` to fetch it."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._tasks_landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        if self._legacy is not None:
            self._legacy.close()
        if self._tasks_landmarker is not None:
            self._tasks_landmarker.close()

    def analyze(self, frame_bgr: np.ndarray) -> FaceSignals:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks = self._landmarks(rgb)
        if landmarks is None:
            return FaceSignals(False, 0.0, 0.0, 0.0, 0.0, None)

        scale = lambda lm: (int(lm.x * width), int(lm.y * height))

        left = [scale(landmarks[i]) for i in LEFT_EYE_IDX]
        right = [scale(landmarks[i]) for i in RIGHT_EYE_IDX]
        mouth = [scale(landmarks[i]) for i in MOUTH_IDX]
        pose_pts = [scale(landmarks[i]) for i in POSE_IDX]

        ear = (_eye_aspect_ratio(left) + _eye_aspect_ratio(right)) / 2.0
        mar = _mouth_aspect_ratio(mouth)
        yaw, pitch = self._head_pose(pose_pts, width, height)

        return FaceSignals(
            detected=True,
            ear=ear,
            mar=mar,
            yaw=yaw,
            pitch=pitch,
            landmarks_px=left + right + mouth + pose_pts,
        )

    def _landmarks(self, rgb: np.ndarray):
        if self._legacy is not None:
            result = self._legacy.process(rgb)
            if not result.multi_face_landmarks:
                return None
            return result.multi_face_landmarks[0].landmark

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - self._t0) * 1000)
        result = self._tasks_landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    @staticmethod
    def _head_pose(image_points: Sequence[Tuple[int, int]],
                   width: int, height: int) -> Tuple[float, float]:
        focal = float(width)
        camera_matrix = np.array(
            [[focal, 0.0, width / 2.0],
             [0.0, focal, height / 2.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)
        image_pts = np.array(image_points, dtype=np.float64)

        ok, rvec, _ = cv2.solvePnP(
            _MODEL_POINTS, image_pts, camera_matrix, distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0
        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
        return float(angles[1]), float(angles[0])
