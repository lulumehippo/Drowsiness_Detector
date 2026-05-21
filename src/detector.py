"""Top-level detection pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import EVENT_LABELS, RuntimeConfig
from .face_analyzer import FaceAnalyzer, FaceSignals
from .jarvis_hud import JarvisHud
from .metrics import MetricsTracker
from .state_machine import EventState, StateMachine
from .yolo_detector import Detection, build_drowsy_detector, build_phone_detector


@dataclass
class FrameResult:
    """Everything ``process_frame`` returns to the caller."""

    annotated: np.ndarray
    fps: float
    signals: FaceSignals
    events: List[EventState]
    detections: List[Detection]


class Detector:
    """Per-frame pipeline orchestrator."""

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self.config = config or RuntimeConfig.default()
        self.face = FaceAnalyzer()
        self.phone = build_phone_detector(self.config)
        self.drowsy_yolo = build_drowsy_detector(self.config)
        self.hud = JarvisHud(
            self.config.palette,
            show_grid=self.config.show_grid,
            lite=self.config.lite_hud,
        )
        self.metrics = MetricsTracker()
        self.state = StateMachine()
        self._register_events()

        self._frame_count = 0
        self._prev_time = time.time()
        self._cached_phone_dets: List[Detection] = []
        self._cached_drowsy_dets: List[Detection] = []
        self._ear_below_started: Optional[float] = None
        self._mar_above_started: Optional[float] = None
        self._distract_started: Optional[float] = None
        self._yolo_drowsy_started: Optional[float] = None

    def _register_events(self) -> None:
        alert = self.config.alert
        self.state.register("drowsy", EVENT_LABELS["drowsy"],
                            alert.drowsy_critical_seconds)
        self.state.register("yawning", EVENT_LABELS["yawning"],
                            alert.drowsy_critical_seconds)
        self.state.register("distracted", EVENT_LABELS["distracted"],
                            alert.distracted_critical_seconds)
        self.state.register("phone", EVENT_LABELS["phone"],
                            alert.phone_critical_seconds)

    def close(self) -> None:
        self.face.close()

    def process_frame(self, frame_bgr: np.ndarray,
                      recording: bool = False) -> FrameResult:
        self._frame_count += 1
        now = time.time()
        fps = 1.0 / max(now - self._prev_time, 1e-6)
        self._prev_time = now

        signals = self.face.analyze(frame_bgr)
        run_yolo = (self._frame_count % self.config.yolo_every_n_frames) == 0
        if run_yolo:
            phone_dets = self.phone.detect(frame_bgr)
            self._cached_phone_dets = phone_dets if phone_dets is not None else []
            drowsy_dets = self.drowsy_yolo.detect(frame_bgr)
            self._cached_drowsy_dets = drowsy_dets if drowsy_dets is not None else []

        observations = self._observations_from_signals(
            signals, now,
            yolo_drowsy_active=(bool(self._cached_drowsy_dets)
                                and self.drowsy_yolo.available),
        )
        observations["phone"] = bool(self._cached_phone_dets) and self.phone.available

        self.state.update(observations, now=now)

        events = list(self.state.events.values())
        detections = list(self._cached_phone_dets) + list(self._cached_drowsy_dets)
        annotated = self.hud.render(
            frame_bgr,
            fps=fps,
            ear=signals.ear,
            mar=signals.mar,
            yaw=signals.yaw,
            pitch=signals.pitch,
            face_detected=signals.detected,
            events=events,
            detection_boxes=[
                (det.x1, det.y1, det.x2, det.y2, det.label, det.confidence)
                for det in detections
            ],
            recording=recording,
        )

        active = {
            event.name: event.elapsed_seconds
            for event in events if event.active
        }
        self.metrics.update(fps, signals.ear, signals.mar, signals.yaw, active)

        return FrameResult(
            annotated=annotated,
            fps=fps,
            signals=signals,
            events=events,
            detections=detections,
        )

    def _observations_from_signals(self, signals: FaceSignals,
                                   now: float,
                                   yolo_drowsy_active: bool = False
                                   ) -> Dict[str, bool]:
        """Drowsy / yawning / distracted observation flags.

        Priority rule: drowsiness wins over distraction. If the eyes
        are already closing, a head drop is read as fatigue (not as
        "looking at a phone").

        Drowsy can be triggered by EITHER:
          * the MediaPipe EAR rule (eyes closed for N seconds), OR
          * the fine-tuned YOLO model emitting a "drowsy" class
            detection sustained for N seconds.

        The two sources are debounced separately, then OR-combined.
        Either one tripping is enough to fire the DROWSY event - this
        catches cases where one detector misses (e.g. MediaPipe fails
        on profile views, YOLO misses on poor lighting).
        """

        face_cfg = self.config.face

        ear_closed = signals.detected and signals.ear < face_cfg.ear_closed
        if ear_closed:
            if self._ear_below_started is None:
                self._ear_below_started = now
            drowsy_from_ear = (
                (now - self._ear_below_started) >= face_cfg.ear_consec_seconds
            )
        else:
            self._ear_below_started = None
            drowsy_from_ear = False

        if yolo_drowsy_active:
            if self._yolo_drowsy_started is None:
                self._yolo_drowsy_started = now
            drowsy_from_yolo = (
                (now - self._yolo_drowsy_started)
                >= face_cfg.yolo_drowsy_consec_seconds
            )
        else:
            self._yolo_drowsy_started = None
            drowsy_from_yolo = False

        drowsy = drowsy_from_ear or drowsy_from_yolo

        mar_open = signals.detected and signals.mar > face_cfg.mar_yawn
        if mar_open:
            if self._mar_above_started is None:
                self._mar_above_started = now
            yawning = (now - self._mar_above_started) >= face_cfg.yawn_consec_seconds
        else:
            self._mar_above_started = None
            yawning = False

        distracted_now = signals.detected and (
            abs(signals.yaw) > face_cfg.yaw_distract_deg
            or signals.pitch < -face_cfg.pitch_distract_deg
        )
        if drowsy or ear_closed or yolo_drowsy_active:
            distracted_now = False

        if distracted_now:
            if self._distract_started is None:
                self._distract_started = now
            distracted = (now - self._distract_started) >= face_cfg.distract_consec_seconds
        else:
            self._distract_started = None
            distracted = False

        return {
            "drowsy": drowsy,
            "yawning": yawning,
            "distracted": distracted,
        }
