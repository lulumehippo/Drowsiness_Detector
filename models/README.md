# models/

Two files are expected here. Both are populated by:

```bash
python scripts/download_models.py
```

| File | Size | Purpose |
|------|------|---------|
| `yolov8n.pt`           | ~6 MB | COCO-pretrained YOLOv8n. Detects cell phones (COCO class 67). |
| `face_landmarker.task` | ~4 MB | MediaPipe Tasks-API face landmarker. Used on Python 3.12+ where the legacy `mp.solutions` namespace is gone. |

A fine-tuned `best.pt` produced by `scripts/train_yolo_drowsy.py`
can be dropped in here too (as `best.pt`), and the runtime will use
it as a second drowsy signal alongside the MediaPipe EAR rule.
TensorRT `.engine` files produced on the Jetson Nano by
`scripts/export_tensorrt.py` are also accepted -- the runtime
auto-detects the file format.
