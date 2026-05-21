"""Export YOLOv8n to a TensorRT ``.engine`` for the Jetson Nano.

The exported ``.engine`` runs ~4-5x faster than the PyTorch ``.pt``
on the Jetson Nano (TensorRT FP16 vs PyTorch CUDA FP32). The runtime
auto-detects the format via Ultralytics' loader, so just point
``run_detector.py --phone-weights models/yolov8n.engine`` at the
output.

IMPORTANT: TensorRT engines are NOT portable across GPUs. Build the
engine ON the Jetson Nano, not on the laptop. The script must be run
from inside the Jetson Nano python environment with the JetPack-
matched TensorRT install (already present on the official JetPack
images).

Usage on the Jetson Nano:

    python scripts/export_tensorrt.py
    # produces models/yolov8n.engine

    # then in another terminal:
    python scripts/run_detector.py --profile jetson \\
        --phone-weights models/yolov8n.engine
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8n to TensorRT engine")
    parser.add_argument("--weights", type=Path,
                        default=MODELS_DIR / "yolov8n.pt",
                        help="Source .pt weights.")
    parser.add_argument("--imgsz", type=int, default=320,
                        help="Static input image size baked into the engine.")
    parser.add_argument("--half", action="store_true", default=True,
                        help="Build an FP16 engine (default).")
    parser.add_argument("--int8", action="store_true",
                        help="Build an INT8 engine instead of FP16 (needs calibration data).")
    parser.add_argument("--workspace", type=int, default=2,
                        help="Workspace size in GB (lower on Nano if you OOM).")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.weights.exists():
        raise SystemExit(f"weights not found: {args.weights}")

    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    print(f"Exporting {args.weights.name} -> TensorRT engine "
          f"(imgsz={args.imgsz}, half={args.half and not args.int8}, int8={args.int8})")
    out = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=args.half and not args.int8,
        int8=args.int8,
        workspace=args.workspace,
        device=0,
    )
    print(f"Wrote: {out}")
    print("Use it with: --phone-weights <path/to/.engine>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
