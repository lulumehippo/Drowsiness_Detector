"""Video recorder for capturing the HUD output to mp4.

Used by ``run_detector.py`` to auto-record every session - the
``recordings/`` directory ends up with a date-stamped mp4 per run.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class VideoRecorder:
    """Frame writer with explicit start / stop / toggle controls."""

    def __init__(self, output_dir: Path, fourcc: str = "mp4v",
                 default_fps: int = 20) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self._default_fps = int(default_fps)
        self._writer: Optional[cv2.VideoWriter] = None
        self._current_path: Optional[Path] = None
        self._started_at: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def current_path(self) -> Optional[Path]:
        return self._current_path

    def toggle(self, frame_size: Tuple[int, int],
               fps: Optional[float] = None) -> Optional[Path]:
        if self.is_recording:
            return self.stop()
        self.start(frame_size, fps)
        return None

    def start(self, frame_size: Tuple[int, int],
              fps: Optional[float] = None) -> None:
        if self.is_recording:
            return
        width, height = frame_size
        target_fps = max(int(round(fps or self._default_fps)), 5)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = self._output_dir / f"session_{timestamp}.mp4"
        self._writer = cv2.VideoWriter(
            str(path), self._fourcc, target_fps, (width, height)
        )
        self._current_path = path
        self._started_at = time.time()
        print(f"[Recorder] started -> {path}")

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            return
        self._writer.write(frame)

    def stop(self) -> Optional[Path]:
        if self._writer is None:
            return None
        self._writer.release()
        elapsed = time.time() - self._started_at
        path = self._current_path
        print(f"[Recorder] stopped after {elapsed:0.1f}s -> {path}")
        self._writer = None
        self._current_path = None
        self._started_at = 0.0
        return path

    def close(self) -> None:
        self.stop()
