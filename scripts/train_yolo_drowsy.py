"""Fine-tune YOLOv5s on the Roboflow drowsy-driver dataset.

This implements the four-step transfer-learning plan from the Project
Proposal:

  Step 1 - start with YOLOv5s pretrained on COCO
  Step 2 - freeze the backbone so only the detection head re-trains
  Step 3 - fine-tune on the labelled face / eye / yawn dataset
  Step 4 - export the fine-tuned model to TensorRT for the Jetson Nano
           (handled separately by scripts/export_tensorrt.py)

Dataset used: https://universe.roboflow.com/yunyeong/drowsy-1v8yi
Roboflow's YOLOv5 and YOLOv8 exports share the SAME directory layout
and label format, so you do NOT need to re-download a v5 archive --
the existing ``drowsy.v1i.yolov8`` folder works as-is.

Expected layout:

    ../dataset/drowsy.v1i.yolov8/
        data.yaml
        train/   (images/ + labels/)
        valid/
        test/

Examples (run from the project root on the Windows GTX 5060 box):

    python scripts/train_yolo_drowsy.py
    python scripts/train_yolo_drowsy.py --epochs 80 --imgsz 640
    python scripts/train_yolo_drowsy.py --data D:\\some\\path\\data.yaml

GTX 5060 / Blackwell notes
==========================

Install the CUDA 12.8 nightly PyTorch wheel before training, otherwise
torch falls back to CPU and an epoch that should be ~30 seconds will
take ~10 minutes:

    pip install --pre torch torchvision --index-url \\
        https://download.pytorch.org/whl/nightly/cu128

Verify:

    python -c "import torch; print(torch.cuda.is_available(), \\
        torch.cuda.get_device_name(0))"

Where do the trained weights go?
-------------------------------

    runs/detect/drowsy_yolov5/weights/best.pt

Pull mAP50 / precision / recall from
``runs/detect/drowsy_yolov5/results.csv`` to populate slide 4. The
live Jetson runtime keeps using the COCO-pretrained ``yolov8n.pt``
for phone detection -- treat this fine-tuned ``best.pt`` as
proposal-aligned evidence-of-training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT.parent / "dataset" / "drowsy.v1i.yolov8" / "data.yaml"


def _check_cuda() -> None:
    try:
        import torch
    except ImportError:
        print("[WARN] torch not importable - install per the docstring above.")
        return
    if not torch.cuda.is_available():
        print("[WARN] torch.cuda.is_available() == False - training on CPU.")
        print("       Install the Blackwell CUDA 12.8 wheel (see docstring).")
        return
    print(f"[CUDA] {torch.cuda.get_device_name(0)}  "
          f"torch={torch.__version__}  cuda={torch.version.cuda}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv5s on the drowsy dataset (proposal plan)"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help=f"Path to data.yaml (default: {DEFAULT_DATA})")
    parser.add_argument("--weights", default="yolov5s.pt",
                        help="Pretrained weights to start from "
                             "(default: yolov5s.pt, downloaded by Ultralytics "
                             "on first call).")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--batch", type=int, default=32,
                        help="Batch size. Drop to 16 / 8 if you OOM.")
    parser.add_argument("--name", default="drowsy_yolov5",
                        help="Run name (folder under runs/detect/).")
    parser.add_argument("--freeze", type=int, default=10,
                        help="Freeze the first N backbone layers "
                             "(Step 2 of the proposal).")
    parser.add_argument("--device", default="0",
                        help="GPU index or 'cpu'.")
    parser.add_argument("--workers", type=int, default=8,
                        help="Dataloader workers (drop on Windows if hangs).")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _check_cuda()

    from ultralytics import YOLO

    if not args.data.exists():
        raise SystemExit(f"data.yaml not found: {args.data}\n"
                         "Pass --data <path/to/data.yaml> or place the "
                         "dataset under ../dataset/drowsy.v1i.yolov8/.")

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        freeze=args.freeze,
        patience=10,
        plots=True,
        device=args.device,
        workers=args.workers,
    )
    print("Training complete. Best weights:",
          Path("runs/detect") / args.name / "weights/best.pt")
    print("Per-epoch metrics:",
          Path("runs/detect") / args.name / "results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
