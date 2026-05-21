"""Iron Man / Jarvis-inspired HUD overlay.

Composites a holographic-looking layer on top of the camera frame
using OpenCV primitives. Two HUD modes:

  * Full mode (laptop / desktop): dimmed grid background, corner
    reticles, animated radial sweep, full metric stack.

  * Lite mode (Jetson Nano default): grid + sweep disabled, fewer
    dashed-arc segments. Saves ~5-10 ms / frame on the Nano CPU.
"""

from __future__ import annotations

import math
import time
from typing import Iterable, List, Tuple

import cv2
import numpy as np

from .config import HudPalette
from .state_machine import EventState


def _alpha_blend(canvas: np.ndarray, overlay: np.ndarray, alpha: float) -> None:
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def _draw_dashed_arc(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    start: float,
    end: float,
    color: Tuple[int, int, int],
    thickness: int = 2,
    segments: int = 32,
    gap: int = 1,
) -> None:
    step = (end - start) / segments
    for i in range(segments):
        if i % (gap + 1) == 0:
            continue
        a0 = math.radians(start + i * step)
        a1 = math.radians(start + (i + 1) * step)
        x0 = int(center[0] + radius * math.cos(a0))
        y0 = int(center[1] + radius * math.sin(a0))
        x1 = int(center[0] + radius * math.cos(a1))
        y1 = int(center[1] + radius * math.sin(a1))
        cv2.line(img, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)


def _draw_corner_frame(img: np.ndarray, palette: HudPalette,
                       thickness: int = 2, inset: int = 20,
                       corner: int = 50) -> None:
    height, width = img.shape[:2]
    color = palette.cyan
    top_left = (inset, inset)
    bottom_right = (width - inset, height - inset)
    pairs = [
        (top_left, (top_left[0] + corner, top_left[1])),
        (top_left, (top_left[0], top_left[1] + corner)),
        ((bottom_right[0], top_left[1]),
         (bottom_right[0] - corner, top_left[1])),
        ((bottom_right[0], top_left[1]),
         (bottom_right[0], top_left[1] + corner)),
        ((top_left[0], bottom_right[1]),
         (top_left[0] + corner, bottom_right[1])),
        ((top_left[0], bottom_right[1]),
         (top_left[0], bottom_right[1] - corner)),
        (bottom_right, (bottom_right[0] - corner, bottom_right[1])),
        (bottom_right, (bottom_right[0], bottom_right[1] - corner)),
    ]
    for (x1, y1), (x2, y2) in pairs:
        cv2.line(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def _draw_grid(img: np.ndarray, palette: HudPalette, spacing: int = 40) -> None:
    overlay = img.copy()
    height, width = img.shape[:2]
    for x in range(0, width, spacing):
        cv2.line(overlay, (x, 0), (x, height), palette.grid, 1)
    for y in range(0, height, spacing):
        cv2.line(overlay, (0, y), (width, y), palette.grid, 1)
    _alpha_blend(img, overlay, alpha=0.25)


def _draw_metric_bar(img: np.ndarray, origin: Tuple[int, int],
                     width: int, height: int, value: float, max_value: float,
                     color: Tuple[int, int, int], palette: HudPalette,
                     label: str, reading: str) -> None:
    x, y = origin
    cv2.rectangle(img, (x, y), (x + width, y + height), palette.background_dim, -1)
    cv2.rectangle(img, (x, y), (x + width, y + height), palette.cyan_soft, 1)
    fill = int(width * min(max(value, 0.0) / max_value, 1.0))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + height), color, -1)
    cv2.putText(img, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, palette.text_dim, 1, cv2.LINE_AA)
    cv2.putText(img, reading, (x + width + 8, y + height - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, palette.text, 1, cv2.LINE_AA)


def _draw_arc_gauge(img: np.ndarray, center: Tuple[int, int], radius: int,
                    palette: HudPalette, progress: float, label: str,
                    value_text: str,
                    color: Tuple[int, int, int] | None = None,
                    lite: bool = False) -> None:
    color = color or palette.cyan
    progress = max(0.0, min(1.0, progress))

    cv2.circle(img, center, radius + 6, palette.background_dim, -1, cv2.LINE_AA)
    if not lite:
        _draw_dashed_arc(img, center, radius + 10, -110, 110,
                         palette.cyan_soft, thickness=1, segments=18, gap=1)
    cv2.ellipse(img, center, (radius, radius), 0,
                -110, -110 + 220 * progress, color, 3, cv2.LINE_AA)
    cv2.ellipse(img, center, (radius, radius), 0,
                -110 + 220 * progress, 110,
                palette.cyan_soft, 1, cv2.LINE_AA)

    val_size, _ = cv2.getTextSize(value_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.putText(img, value_text,
                (center[0] - val_size[0] // 2, center[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, palette.text, 1, cv2.LINE_AA)

    scale = 0.45
    lab_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    max_label_w = radius * 2 + 30
    if lab_size[0] > max_label_w:
        scale = scale * max_label_w / lab_size[0]
        lab_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.putText(img, label,
                (center[0] - lab_size[0] // 2, center[1] + radius + 18),
                cv2.FONT_HERSHEY_SIMPLEX, scale, palette.text_dim, 1, cv2.LINE_AA)


class JarvisHud:
    """Renders the holographic overlay on top of a BGR frame."""

    def __init__(self, palette: HudPalette, show_grid: bool = True,
                 lite: bool = False) -> None:
        self._palette = palette
        self._show_grid = show_grid
        self._lite = lite
        self._sweep_t0 = time.time()

    def render(
        self,
        frame: np.ndarray,
        *,
        fps: float,
        ear: float,
        mar: float,
        yaw: float,
        pitch: float,
        face_detected: bool,
        events: List[EventState],
        detection_boxes: Iterable[Tuple[int, int, int, int, str, float]] = (),
        recording: bool = False,
    ) -> np.ndarray:
        canvas = frame.copy()
        height, width = canvas.shape[:2]
        palette = self._palette

        # 1) dim background and (optional) grid
        dim = np.full_like(canvas, palette.background_dim)
        _alpha_blend(canvas, dim, alpha=0.30)
        if self._show_grid:
            _draw_grid(canvas, palette)

        # 2) corner reticle frame
        _draw_corner_frame(canvas, palette)

        # 3) header bar
        cv2.rectangle(canvas, (20, 20), (width - 20, 60),
                      palette.background_dim, -1)
        cv2.rectangle(canvas, (20, 20), (width - 20, 60), palette.cyan_soft, 1)
        cv2.putText(canvas, "J.A.R.V.I.S. // DRIVER MONITOR",
                    (36, 48), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                    palette.cyan, 1, cv2.LINE_AA)
        cv2.putText(canvas, time.strftime("%H:%M:%S"),
                    (width - 130, 48), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                    palette.text, 1, cv2.LINE_AA)
        if recording:
            cv2.circle(canvas, (width - 160, 40), 6, palette.red_alert, -1)
            cv2.putText(canvas, "REC", (width - 150, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, palette.red_alert, 1,
                        cv2.LINE_AA)

        # 4) left-side metric stack
        bar_x, bar_w, bar_h = 40, 180, 12
        spacing, bar_y0 = 38, 100
        _draw_metric_bar(canvas, (bar_x, bar_y0), bar_w, bar_h,
                         ear, 0.40, palette.cyan, palette,
                         "EAR / EYE OPENNESS", f"{ear:0.3f}")
        _draw_metric_bar(canvas, (bar_x, bar_y0 + spacing), bar_w, bar_h,
                         mar, 1.00, palette.amber, palette,
                         "MAR / MOUTH OPENING", f"{mar:0.3f}")
        _draw_metric_bar(canvas, (bar_x, bar_y0 + spacing * 2), bar_w, bar_h,
                         abs(yaw) / 90.0, 1.0, palette.gold, palette,
                         "HEAD YAW", f"{yaw:+0.1f} deg")
        _draw_metric_bar(canvas, (bar_x, bar_y0 + spacing * 3), bar_w, bar_h,
                         abs(pitch) / 90.0, 1.0, palette.gold, palette,
                         "HEAD PITCH", f"{pitch:+0.1f} deg")
        _draw_metric_bar(canvas, (bar_x, bar_y0 + spacing * 4), bar_w, bar_h,
                         min(fps, 60) / 60.0, 1.0, palette.cyan, palette,
                         "PIPELINE FPS", f"{fps:0.1f}")

        # 5) right-side detector arc gauges
        ring_x = width - 90
        ring_y0 = 110
        ring_step = 80
        for index, event in enumerate(events):
            color = palette.red_alert if event.critical else (
                palette.amber if event.active else palette.cyan_soft)
            progress = (
                min(event.elapsed_seconds / event.critical_seconds, 1.0)
                if event.critical_seconds > 0 else 0.0
            )
            _draw_arc_gauge(
                canvas, (ring_x, ring_y0 + index * ring_step),
                radius=24, palette=palette,
                progress=progress, label=event.label,
                value_text=f"{event.elapsed_seconds:0.1f}s",
                color=color, lite=self._lite,
            )

        # 6) face-detection breadcrumb
        status_text = "LOCK: FACE DETECTED" if face_detected else "LOCK: SEARCHING..."
        status_color = palette.cyan if face_detected else palette.amber
        cv2.putText(canvas, status_text, (40, height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1, cv2.LINE_AA)

        # 7) YOLO detection boxes in HUD style
        for x1, y1, x2, y2, label, conf in detection_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), palette.amber, 2, cv2.LINE_AA)
            tag = f"{label} {conf:0.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x1, y1 - th - 8), (x1 + tw + 8, y1),
                          palette.background_dim, -1)
            cv2.putText(canvas, tag, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, palette.amber, 1, cv2.LINE_AA)

        # 8) critical banner
        if any(event.critical for event in events):
            self._draw_critical_banner(canvas, events)

        # 9) decorative radial sweep (skipped in lite mode)
        if not self._lite:
            sweep_x = width // 2 + 60
            sweep_y = height - 70
            self._draw_sweep(canvas, (sweep_x, sweep_y), 36)

        return canvas

    def _draw_critical_banner(self, canvas: np.ndarray,
                              events: Iterable[EventState]) -> None:
        palette = self._palette
        height, width = canvas.shape[:2]
        flash = (math.sin(time.time() * 8.0) + 1.0) * 0.5
        red = (60, 60, int(180 + 75 * flash))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (20, 20), (width - 20, height - 20),
                      red, 6, cv2.LINE_AA)
        _alpha_blend(canvas, overlay, alpha=0.55)

        banner_y = 80
        cv2.rectangle(canvas, (width // 2 - 240, banner_y),
                      (width // 2 + 240, banner_y + 56),
                      palette.background_dim, -1)
        cv2.rectangle(canvas, (width // 2 - 240, banner_y),
                      (width // 2 + 240, banner_y + 56),
                      red, 2, cv2.LINE_AA)

        criticals = [event for event in events if event.critical]
        text = "CRITICAL: " + " + ".join(event.label for event in criticals)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
        cv2.putText(canvas, text,
                    (width // 2 - tw // 2, banner_y + 36),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, palette.text, 2, cv2.LINE_AA)

        duration_text = "  ".join(
            f"{event.label}: {event.elapsed_seconds:0.1f}s"
            for event in criticals
        )
        (dw, _), _ = cv2.getTextSize(duration_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(canvas, duration_text,
                    (width // 2 - dw // 2, banner_y + 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, palette.amber, 1, cv2.LINE_AA)

    def _draw_sweep(self, canvas: np.ndarray, center: Tuple[int, int],
                    radius: int) -> None:
        palette = self._palette
        elapsed = time.time() - self._sweep_t0
        angle = (elapsed * 90.0) % 360.0

        cv2.circle(canvas, center, radius, palette.cyan_soft, 1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius - 12, palette.cyan_soft, 1, cv2.LINE_AA)
        cv2.circle(canvas, center, 3, palette.cyan, -1, cv2.LINE_AA)
        end_x = int(center[0] + radius * math.cos(math.radians(angle)))
        end_y = int(center[1] + radius * math.sin(math.radians(angle)))
        cv2.line(canvas, center, (end_x, end_y), palette.cyan, 1, cv2.LINE_AA)
