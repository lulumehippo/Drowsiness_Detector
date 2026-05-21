"""Print the class names baked into a YOLO ``.pt`` / ``.engine`` file.

Useful for sanity-checking a freshly-trained checkpoint or a downloaded
weight file before you wire it into ``src/config.py``. Loads the model
with Ultralytics and dumps the ``names`` dictionary.

Usage:

    python scripts/inspect_weights.py runs/detect/drowsy_yolov5/weights/best.pt
    python scripts/inspect_weights.py models/yolov8n.pt
    python scripts/inspect_weights.py models/best.engine
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect YOLO class names")
    parser.add_argument("weights", type=Path,
                        help="Path to a .pt or .engine file.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.weights.exists():
        print(f"[ERR] file not found: {args.weights}")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERR] ultralytics not installed. `pip install ultralytics`.")
        return 1

    print(f"Loading {args.weights} ...")
    model = YOLO(str(args.weights))
    names = getattr(model, "names", None) or getattr(model.model, "names", None)
    if not names:
        print("[ERR] no `names` attribute found on the model.")
        return 1

    print()
    print(f"  classes ({len(names)}):")
    for class_id, name in sorted(names.items()):
        print(f"    {class_id:3d} = {name}")
    print()
    print("Update src/config.py YoloModels accordingly:")
    print("  drowsy_class_ids = (<id of the 'drowsy' class>,)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
