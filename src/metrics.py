"""Live metrics tracker for the session."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class MetricsTracker:
    """Aggregates frame-level signals for end-of-session reporting."""

    fps_samples: List[float] = field(default_factory=list)
    ear_samples: List[float] = field(default_factory=list)
    mar_samples: List[float] = field(default_factory=list)
    yaw_samples: List[float] = field(default_factory=list)
    event_frames: Dict[str, int] = field(default_factory=dict)
    event_seconds: Dict[str, float] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    total_frames: int = 0

    def update(self, fps: float, ear: float, mar: float, yaw: float,
               active_events: Dict[str, float]) -> None:
        # Re-anchor the session timer on the FIRST frame, so the reported
        # Duration matches (Frames / Avg FPS) instead of including engine
        # load + camera warmup time.
        if self.total_frames == 0:
            self.start_time = time.time()
        self.total_frames += 1
        self.fps_samples.append(fps)
        self.ear_samples.append(ear)
        self.mar_samples.append(mar)
        self.yaw_samples.append(abs(yaw))

        for name, elapsed in active_events.items():
            self.event_frames[name] = self.event_frames.get(name, 0) + 1
            self.event_seconds[name] = max(self.event_seconds.get(name, 0.0), elapsed)

    def session_seconds(self) -> float:
        return max(time.time() - self.start_time, 1e-6)

    def summary(self) -> str:
        if not self.fps_samples:
            return "[Metrics] No frames captured."

        denom = max(self.total_frames, 1)
        lines = [
            "",
            "=" * 60,
            "  SESSION METRICS SUMMARY",
            "=" * 60,
            f"  Frames processed   : {self.total_frames}",
            f"  Duration           : {self.session_seconds():.1f} s",
            f"  Average FPS        : {float(np.mean(self.fps_samples)):.1f}",
            f"  Min / Max FPS      : {float(np.min(self.fps_samples)):.1f} / "
            f"{float(np.max(self.fps_samples)):.1f}",
            f"  Average EAR        : {float(np.mean(self.ear_samples)):.3f}",
            f"  Average MAR        : {float(np.mean(self.mar_samples)):.3f}",
            f"  Average |Yaw|      : {float(np.mean(self.yaw_samples)):.1f} deg",
        ]

        if self.event_frames:
            lines.append("")
            lines.append("  EVENT EXPOSURE")
            for name in sorted(self.event_frames):
                frames = self.event_frames[name]
                share = 100.0 * frames / denom
                peak = self.event_seconds.get(name, 0.0)
                lines.append(
                    f"    {name:14s} frames={frames:5d} ({share:5.1f}%)  "
                    f"peak duration={peak:5.2f}s"
                )

        lines.append("=" * 60)
        return "\n".join(lines)
