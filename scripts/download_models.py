"""Fetch the model files the detector needs.

Two files end up under ``models/``:

  * ``yolov8n.pt``           - COCO-pretrained YOLOv8n. Used for phone
                                detection (COCO class 67 = cell phone).
  * ``face_landmarker.task`` - MediaPipe Tasks-API face landmarker
                                bundle. Only consumed on Python 3.12+
                                where the legacy ``mp.solutions``
                                namespace was dropped; harmless to
                                have around otherwise.

Usage:

    python scripts/download_models.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

WEIGHTS = {
    "yolov8n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def _download(name: str, url: str) -> bool:
    target = MODELS_DIR / name
    if target.exists() and target.stat().st_size > 0:
        size_mb = target.stat().st_size / 1e6
        print(f"[skip] {name} already present ({size_mb:0.1f} MB)")
        return True
    print(f"[get ] {name}  <-  {url}")
    try:
        urllib.request.urlretrieve(url, target)
        size_mb = target.stat().st_size / 1e6
        print(f"       saved {target} ({size_mb:0.1f} MB)")
        return True
    except Exception as exc:
        print(f"       FAILED: {exc}")
        return False


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, url in WEIGHTS.items():
        if not _download(name, url):
            ok = False
    if not ok:
        print("\n[ERR] one or more downloads failed - check your network.")
        return 1
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
