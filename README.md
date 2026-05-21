# Drowsiness and Distraction Detector

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: Jetson Nano](https://img.shields.io/badge/edge-Jetson%20Nano-success.svg)](docs/RUNBOOK.md)
[![UI: Jarvis HUD](https://img.shields.io/badge/UI-Jarvis%20HUD-00bcd4.svg)](#user-interface)

> **DATA 690 - Applied Artificial Intelligence**
> Jetson Nano Edge Deployment Project - Luke Lu

A real-time driver-monitoring system that watches for **drowsiness**,
**yawning**, **distraction**, and **phone use** from a single webcam,
running on a Jetson Nano. Alerts are surfaced through an Iron Man /
J.A.R.V.I.S.-styled holographic HUD with per-event live duration
counters and a flashing CRITICAL banner when an event crosses its
hold-time threshold.

| # | Event | Signal |
|---|-------|--------|
| 1 | Drowsiness  | Eye Aspect Ratio (EAR) collapsing below threshold for N seconds |
| 2 | Yawning     | Mouth Aspect Ratio (MAR) above threshold |
| 3 | Distraction | Head yaw or pitch outside the safe cone |
| 4 | Phone use   | YOLOv8n detection of a cell phone in the cabin |

A priority rule resolves ambiguous head drops: when EAR is also low,
the system reports DROWSY rather than DISTRACTED so a single
nodding-off event is not mis-classified.

---

## Quick Start

```bash
git clone <this-repo>.git
cd DATA_690_drowsiness_detector_luke_lu
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py   # yolov8n.pt + face_landmarker.task
python scripts/run_detector.py      # webcam, auto-records to recordings/
```

Press `Q` to quit. Press `R` to toggle recording.

On the Jetson Nano, use Docker (avoids the JetPack-matched
PyTorch-wheel hunt entirely):

```bash
sudo docker build -f docker/Dockerfile.jetson -t ddd:jetson .
bash docker/run.sh                 # headless, auto-records mp4
bash docker/run.sh --x11           # open HUD preview window
```

For the full Windows-PC + Jetson-Nano walkthrough (training on a
GTX 5060, deploying to the Nano via Docker, optional TensorRT
export), see [**docs/RUNBOOK.md**](docs/RUNBOOK.md).

If FPS is below your target, read
[**docs/PERFORMANCE.md**](docs/PERFORMANCE.md) - it lists the four
knobs that matter and the expected speedup of each.

---

## What Runs Where

| Action | Windows PC (GTX 5060) | Jetson Nano | Notes |
|--------|------------------------|-------------|-------|
| `download_models.py`     | yes | yes | one-time per machine |
| `train_yolo_drowsy.py`   | yes | no  | needs the Blackwell-aware CUDA 12.8 PyTorch nightly; see RUNBOOK |
| `export_tensorrt.py`     | no  | yes | TensorRT engines are not portable across GPUs |
| `run_detector.py --profile default` | yes | no  | laptop demo |
| `run_detector.py --profile jetson`  | no  | yes | imgsz=320, YOLO every 5 frames |

---

## User Interface

Rendered entirely with OpenCV - no extra UI toolkit, no GPU compositor.

| HUD region          | What it shows |
|---------------------|---------------|
| Top banner          | Session clock + recording indicator (red dot + REC) |
| Left metric stack   | Live EAR, MAR, head yaw, head pitch, FPS bars |
| Right ring gauges   | One arc gauge per event (drowsy / yawning / distracted / phone). The arc fills as the event accumulates time; the colour flips amber -> red when it crosses critical. |
| Centre top banner   | Appears only on critical events. Flashing red border, large `CRITICAL: ...` text, and per-event live durations. |
| Lite mode (Jetson)  | Grid + radial sweep disabled, fewer dashed segments. ~5-10 ms / frame saved on Nano. |

---

## Project Structure

```
DATA_690_drowsiness_detector_luke_lu/
|-- src/
|   |-- config.py             # RuntimeConfig.default() + .jetson() profiles
|   |-- face_analyzer.py      # MediaPipe (Tasks API + legacy fallback)
|   |-- yolo_detector.py      # Ultralytics YOLO wrapper (phone only, pt or engine)
|   |-- state_machine.py      # Per-event elapsed-time tracking
|   |-- jarvis_hud.py         # Holographic OpenCV overlay (full / lite modes)
|   |-- recorder.py           # Auto-record + R-toggle mp4 writer
|   |-- metrics.py            # Session summary
|   `-- detector.py           # The orchestrator
|-- scripts/
|   |-- run_detector.py       # Live camera + auto-record (THE entry point)
|   |-- download_models.py    # Fetch yolov8n.pt + face_landmarker.task
|   |-- train_yolo_drowsy.py  # Fine-tune YOLOv5s on the drowsy dataset (proposal plan)
|   `-- export_tensorrt.py    # Build a .engine on the Jetson for ~4x speedup
|-- docker/
|   |-- Dockerfile.jetson     # l4t-pytorch based image for the Nano
|   |-- run.sh                # Launch helper (camera passthrough + X11 + mounts)
|   `-- MEDIAPIPE_AARCH64.md  # Fallback recipes if mediapipe wheel is missing
|-- models/                   # yolov8n.pt + face_landmarker.task (downloaded)
|-- recordings/               # mp4 output of every session
|-- docs/
|   |-- architecture.md
|   |-- RUNBOOK.md            # Windows training -> Jetson Nano Docker deployment
|   `-- PERFORMANCE.md        # FPS tuning cheat sheet
|-- requirements.txt
|-- LICENSE
|-- .gitignore
`-- README.md
```

---

## Models and Data

| Component   | Backbone                              | Weights                | Source |
|-------------|---------------------------------------|------------------------|--------|
| Face mesh   | MediaPipe Face Mesh / Face Landmarker | `face_landmarker.task` (Tasks API) or bundled (legacy) | Google |
| Phone       | YOLOv8n, COCO class 67 (cell phone)   | `models/yolov8n.pt` or `.engine` | Ultralytics |
| Drowsy (cross-check) | YOLOv5s, fine-tuned on `Drowsiness Detection.v4i.yolov8` (class 1 = drowsy) | `models/best.pt` or `.engine` | proposal-aligned transfer learning |

**Two-source drowsy detection.** The DROWSY event fires when EITHER
the MediaPipe EAR rule (eyes closed for N seconds) OR the fine-tuned
YOLOv5s emits a sustained "drowsy" class detection. Either source
tripping is enough -- this cuts false negatives when one detector
misses (MediaPipe fails on profile views, YOLO misses in poor lighting).

### Dataset

| Dataset | Stats | Used for |
|---------|-------|----------|
| **Drowsiness Detection v4i** (Roboflow) | 12,828 images, 2 classes (`awake` / `drowsy`), 640 x 640 | Consumed by `scripts/train_yolo_drowsy.py` for the YOLOv5s fine-tune |

Source: [https://universe.roboflow.com](https://universe.roboflow.com)
(search `Drowsiness Detection v4i`). The dataset is not redistributed
here; place its `data.yaml` under `../dataset/` or pass `--data <path>`
to the training script.

For the four-step proposal-aligned YOLOv5s fine-tune on a GTX 5060,
see [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## Hotkeys

| Key | Action |
|-----|--------|
| `Q` | Quit and print the session summary |
| `R` | Toggle .mp4 recording (saved under `recordings/`) |

Recording auto-starts at launch unless you pass `--no-auto-record`.

---

## Acknowledgements

- **Ultralytics YOLOv8** - https://github.com/ultralytics/ultralytics
- **MediaPipe Face Landmarker** - https://developers.google.com/mediapipe
- Iron Man and J.A.R.V.I.S. visual references are inspirational only;
  no copyrighted assets are bundled.

## License

[MIT](LICENSE) - Luke Lu, 2026.
