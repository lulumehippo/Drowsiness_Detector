"""Run the Drowsiness and Distraction Detector on a live camera.

By default the session is auto-recorded to ``recordings/session_<ts>.mp4``.
Press ``Q`` to quit. Press ``R`` to toggle recording on or off.

Examples:

    # Laptop / desktop demo (auto-record on)
    python scripts/run_detector.py

    # Jetson Nano (optimised defaults: imgsz=320, YOLO every 5 frames)
    python scripts/run_detector.py --profile jetson

    # Use a non-default camera index
    python scripts/run_detector.py --camera 1

    # Disable auto-record (still toggle-able with R)
    python scripts/run_detector.py --no-auto-record

    # Use a TensorRT-exported phone detector
    python scripts/run_detector.py --profile jetson \\
        --phone-weights models/yolov8n.engine
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import RECORDINGS_DIR, RuntimeConfig, YoloModels  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.recorder import VideoRecorder  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drowsiness and Distraction Detector")
    parser.add_argument("--profile", choices=("default", "jetson"),
                        default="default",
                        help="Tuning profile (default = laptop, jetson = Nano).")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (passed to cv2.VideoCapture).")
    parser.add_argument("--width", type=int, default=None,
                        help="Capture width (optional override).")
    parser.add_argument("--height", type=int, default=None,
                        help="Capture height (optional override).")
    parser.add_argument("--no-auto-record", dest="auto_record",
                        action="store_false",
                        help="Do NOT auto-start recording at launch (R still toggles).")
    parser.add_argument("--no-grid", action="store_true",
                        help="Disable the holographic grid in the HUD.")
    parser.add_argument("--phone-weights", type=Path, default=None,
                        help="Override the phone-detector weights path "
                             "(use a .engine for TensorRT).")
    parser.add_argument("--drowsy-weights", type=Path, default=None,
                        help="Override the fine-tuned drowsy detector "
                             "weights path. Optional - omitted means only "
                             "the MediaPipe EAR rule drives the DROWSY event.")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Override YOLO imgsz (overrides the profile).")
    parser.add_argument("--every-n", type=int, default=None,
                        help="Run YOLO every N frames (overrides the profile).")
    parser.add_argument("--headless", action="store_true",
                        help="Do not open a preview window (use this inside "
                             "Docker without X11 forwarding). Recording still works.")
    parser.add_argument("--rec-fps", type=int, default=None,
                        help="Override the fps written into the mp4 header. "
                             "Match your measured FPS so playback length equals "
                             "real-time. Default = profile's target_fps.")
    parser.set_defaults(auto_record=True)
    return parser.parse_args()


def _build_config(args: argparse.Namespace) -> RuntimeConfig:
    base = RuntimeConfig.jetson() if args.profile == "jetson" else RuntimeConfig.default()
    yolo = base.yolo
    if (args.phone_weights or args.drowsy_weights
            or args.imgsz is not None):
        yolo = YoloModels(
            phone_weights=args.phone_weights or yolo.phone_weights,
            phone_class_ids=yolo.phone_class_ids,
            drowsy_weights=args.drowsy_weights or yolo.drowsy_weights,
            drowsy_class_ids=yolo.drowsy_class_ids,
            confidence=yolo.confidence,
            drowsy_confidence=yolo.drowsy_confidence,
            imgsz=args.imgsz if args.imgsz is not None else yolo.imgsz,
        )
    return RuntimeConfig(
        face=base.face,
        alert=base.alert,
        yolo=yolo,
        palette=base.palette,
        yolo_every_n_frames=args.every_n if args.every_n is not None
                            else base.yolo_every_n_frames,
        target_fps=base.target_fps,
        show_grid=base.show_grid and not args.no_grid,
        lite_hud=base.lite_hud,
        profile_name=base.profile_name,
    )


def main() -> int:
    args = _parse_args()
    config = _build_config(args)
    print(f"[Profile] {config.profile_name}  "
          f"imgsz={config.yolo.imgsz}  every_n={config.yolo_every_n_frames}  "
          f"grid={config.show_grid}  lite_hud={config.lite_hud}")

    detector = Detector(config)
    rec_fps = args.rec_fps if args.rec_fps is not None else config.target_fps
    recorder = VideoRecorder(RECORDINGS_DIR, default_fps=rec_fps)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Unable to open camera index {args.camera}")
        return 1
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Camera] index={args.camera}  {width}x{height}")
    if args.headless:
        print("[Mode  ] headless - no preview window. Ctrl+C to stop.")
    else:
        print("[Hotkeys] Q quit  |  R toggle recording")

    if args.auto_record:
        recorder.start((width, height), fps=rec_fps)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Camera] read failed - exiting")
                break

            result = detector.process_frame(frame, recording=recorder.is_recording)
            recorder.write(result.annotated)

            if not args.headless:
                cv2.imshow("J.A.R.V.I.S. // Drowsiness & Distraction Detector",
                           result.annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    recorder.toggle((width, height), fps=rec_fps)
    except KeyboardInterrupt:
        print("\n[Main  ] Ctrl+C received - shutting down")
    finally:
        recorder.close()
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print(detector.metrics.summary())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
