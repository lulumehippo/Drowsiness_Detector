# Performance Tuning Cheat Sheet

The Jetson Nano is constrained. The pipeline has four knobs that
matter; pulling all of them moves a 1-2 FPS demo up to 18-22 FPS.

## The four knobs (in order of impact)

### 1. Get YOLO off the CPU  (3-10x speedup)

On a fresh JetPack image, `pip install ultralytics` will silently
install a **CPU-only** PyTorch wheel from PyPI. YOLOv8n on the
Nano's ARM A57 CPU takes ~700 ms / frame.

Install the JetPack-matched PyTorch wheel from NVIDIA (see
[RUNBOOK.md](RUNBOOK.md) section C2). With CUDA enabled on the
Nano's Maxwell GPU you drop to ~150-200 ms / frame.

Verify:

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

### 2. Export TensorRT  (3-5x further speedup)

PyTorch CUDA on the Maxwell GPU is slow at ~150 ms / frame. A FP16
TensorRT engine cuts that to ~40 ms / frame.

```bash
python scripts/export_tensorrt.py --imgsz 320
python scripts/run_detector.py --profile jetson --phone-weights models/yolov8n.engine
```

**Engines are not portable.** Build on the Jetson, never on the laptop.

### 3. Lower imgsz  (~2x speedup, small accuracy hit)

The Jetson profile already uses `imgsz=320`. Push further to 256 if
you still need more headroom:

```bash
python scripts/run_detector.py --profile jetson --imgsz 256
```

You will start missing small phones at this size; 320 is the sweet
spot for in-cabin phone detection.

### 4. Skip frames for YOLO  (linear speedup)

The Jetson profile runs YOLO **every 5th** frame; MediaPipe still
runs every frame so EAR / yaw stay responsive. Push harder if needed:

```bash
python scripts/run_detector.py --profile jetson --every-n 8
```

Phone detection cadence drops to ~1.5 Hz at 12 FPS / every_n=8 -
still fast enough to catch a held-up phone.

## What each profile gives you

| Profile | imgsz | every_n | grid | sweep | Target |
|---------|-------|---------|------|-------|--------|
| `default` (laptop) | 480 | 1 | on  | on  | 25+ FPS on a modern x86 |
| `jetson` (Nano)    | 320 | 5 | off | off | 15+ FPS on Maxwell, 22+ FPS w/ TensorRT |

## Quick diagnosis ladder

If you are at **1-2 FPS** on the Nano:

1. Verify `torch.cuda.is_available() == True`. If False, fix that first
   (RUNBOOK C2). Single biggest win, ~5x speedup.
2. Confirm you launched with `--profile jetson`, not the default.
3. Try `--phone-weights models/yolov8n.engine` after exporting the engine.
4. Push `--imgsz 256 --every-n 8` if you still need more.

If you are at **5-8 FPS** on the Nano:

1. Skipping straight to TensorRT export is the biggest remaining lever.
2. Check that `top` shows a Python process consuming GPU, not just CPU
   (look for `tegrastats` and check the GR3D field; it should be > 50%).

If you are at **15-20 FPS** on the Nano:

You are essentially at the practical ceiling for this pipeline on the
Nano. Going higher requires removing YOLO entirely (`--every-n` very
large or commenting out the phone observation in `detector.py`).

## What does NOT help

- Disabling MediaPipe iris refinement (already off by default)
- Building a CPU-only OpenCV from source (negligible)
- Lowering camera resolution below 640x480 (camera reads are
  cheap; the bottleneck is YOLO)
