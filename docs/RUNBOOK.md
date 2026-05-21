# Runbook -- Windows PC (GTX 5060) + Jetson Nano (Docker)

End-to-end instructions for the whole project lifecycle:

  1. Set up the Windows machine with a Blackwell-aware CUDA PyTorch.
  2. (Optional) Fine-tune YOLOv8n on the NTHU dataset on the GTX 5060.
  3. Transfer the repo + weights to the Jetson Nano.
  4. **Build a Docker image on the Nano** (using NVIDIA's official
     `l4t-pytorch` base) -- this is what side-steps the
     "ensurepip / python3-venv missing / wrong torch wheel" pain.
  5. (Recommended) Export a TensorRT engine inside the container for
     ~4x speedup.
  6. Run the live demo on the Nano webcam; auto-recorded mp4 is the
     class-presentation artefact.

```
+--------------------+         +----------------------------+
|  Windows PC        |   --->  |  Jetson Nano               |
|  (GTX 5060)        |  SCP    |  (Docker, no venv)         |
|                    |         |                            |
|  - train YOLOv8n   |         |  - build image once        |
|  - sanity check    |         |  - run container per demo  |
|    with webcam     |         |  - mp4 lands in ./recordings|
+--------------------+         +----------------------------+
```

---

## Phase A -- Windows PC (GTX 5060)

### A1. Clone and create a venv (Windows side is fine)

```powershell
cd "C:\Users\lulum\Documents\umbc\DATA 690\Project\DATA_690_drowsiness_detector_luke_lu"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### A2. Install a Blackwell-aware PyTorch (critical)

PyPI's default torch wheel is **CPU-only**, and the stable CUDA 12.4
/ 12.1 wheels do not ship sm_120 (Blackwell) kernels - GPU training
silently runs on the CPU at ~1/10th speed.

```powershell
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Verify:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.version.cuda)"
# Expected: True NVIDIA GeForce RTX 5060 12.8
```

### A3. Fetch the runtime model files

```powershell
python scripts\download_models.py
```

You get two files under `models\`:

```
models\yolov8n.pt              ~6 MB
models\face_landmarker.task    ~4 MB
```

### A4. Live webcam sanity check

```powershell
python scripts\run_detector.py
```

### A5. Proposal-aligned YOLOv5s fine-tune (~10-20 min on GTX 5060)

This implements the four-step transfer-learning plan from the
Project Proposal:

  1. Start from COCO-pretrained ``yolov5s.pt``
  2. Freeze the backbone (``--freeze 10``) so only the detection head retrains
  3. Fine-tune on the labelled Roboflow drowsy dataset
  4. Export the result to TensorRT on the Jetson side (see Phase C4)

```powershell
python scripts\train_yolo_drowsy.py
# defaults to ..\dataset\drowsy.v1i.yolov8\data.yaml, 50 epochs, imgsz=480
```

Best weights      -> `runs\detect\drowsy_yolov5\weights\best.pt`
Per-epoch metrics -> `runs\detect\drowsy_yolov5\results.csv`

> Roboflow's YOLOv5 and YOLOv8 exports share the SAME folder layout
> and label format, so the existing `drowsy.v1i.yolov8` archive is
> what `train_yolo_drowsy.py` consumes -- no need to re-download a
> v5-specific export.

Pull the final mAP50 / precision / recall numbers from
`results.csv` into slide 4 (Data Used).

The live runtime still uses ``models/yolov8n.pt`` for phone detection
(COCO class 67); the YOLOv5s fine-tune above is proposal-aligned
evidence-of-training.

---

## Phase B -- Transfer to the Jetson Nano

```powershell
Remove-Item -Recurse -Force runs, .venv -ErrorAction SilentlyContinue
Compress-Archive -Path .\* -DestinationPath ..\DATA_690_drowsiness_detector_luke_lu.zip -Force
scp ..\DATA_690_drowsiness_detector_luke_lu.zip jetson@<nano-ip>:~
```

---

## Phase C -- Jetson Nano (Docker)

### C1. Why Docker, not venv

Trying `python3 -m venv .venv` on a stock JetPack image throws:

```
ensurepip is not available. On Debian/Ubuntu systems, you need to
install the python3-venv package using the following command.
    apt install python3.8-venv
```

You could fix it with `apt install python3.8-venv` and then fight
with NVIDIA forum threads to find the right PyTorch wheel for your
JetPack version. **Don't.** NVIDIA publishes Docker images that
already contain a JetPack-matched CUDA + cuDNN + TensorRT + PyTorch
+ torchvision built for the Nano's Maxwell GPU. One `docker build`
and you are done.

### C2. Confirm Docker can see the GPU

```bash
sudo docker info | grep -i runtime
# Expected to include: Runtimes: nvidia runc io.containerd.runc.v2

sudo docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-base:r32.7.1 \
    nvidia-smi-l4t || true
```

If `nvidia` is not in the runtime list, install the toolkit:

```bash
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### C3. Build the project image

```bash
unzip DATA_690_drowsiness_detector_luke_lu.zip -d ddd
cd ddd
sudo docker build -f docker/Dockerfile.jetson -t ddd:jetson .
```

**Picking the right base image for your JetPack version:**

| Your JetPack | Image tag to pass via `--build-arg BASE_IMAGE=` |
|---|---|
| 4.6.1 (original Nano, default) | `nvcr.io/nvidia/l4t-pytorch:r32.7.1-pth1.10-py3` *(this is the Dockerfile default)* |
| 4.6.0                          | `nvcr.io/nvidia/l4t-pytorch:r32.6.1-pth1.9-py3` |
| 5.1.x (Orin Nano)              | `nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3` |
| 6.x   (Orin Nano)              | `nvcr.io/nvidia/l4t-pytorch:r36.2.0-pth2.1-py3` |

Find your JetPack version:

```bash
cat /etc/nv_tegra_release
sudo apt-cache show nvidia-jetpack 2>/dev/null | grep Version | head -1
```

If your version is anything other than 4.6.1, rebuild with the
override:

```bash
sudo docker build \
    --build-arg BASE_IMAGE=nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3 \
    -f docker/Dockerfile.jetson -t ddd:jetson .
```

### C4. Run the live demo

The repo includes `docker/run.sh` that wires up the camera device,
the recordings bind-mount, and (optionally) X11 forwarding.

**Headless** (no preview window; auto-record to `recordings/`):

```bash
bash docker/run.sh
# Ctrl+C to stop. mp4 ends up in ./recordings/session_<timestamp>.mp4
```

**With X11 preview** (you can SEE the HUD on the Nano display):

```bash
bash docker/run.sh --x11
# Press R to toggle recording, Q to quit
```

**Different camera device** (default is /dev/video0):

```bash
bash docker/run.sh --camera 1
```

**Pass extra flags through to `run_detector.py`** (after `--`):

```bash
bash docker/run.sh -- --no-auto-record --every-n 8 --imgsz 256
```

### C5. (Recommended) Build a TensorRT engine for ~4x speedup

Engines are NOT portable - build INSIDE the same Docker container
that will use it.

Start an interactive shell in the image:

```bash
sudo docker run --rm -it --runtime nvidia \
    -v "$(pwd)/models:/app/models" \
    ddd:jetson bash
```

Inside the container:

```bash
# Phone detector (COCO-pretrained)
python3 scripts/export_tensorrt.py --imgsz 320
# writes models/yolov8n.engine

# Drowsy detector (your fine-tune) -- only if best.pt is present
python3 scripts/export_tensorrt.py --weights models/best.pt --imgsz 320
# writes models/best.engine

exit
```

Now run with both engines:

```bash
bash docker/run.sh -- \
    --phone-weights  models/yolov8n.engine \
    --drowsy-weights models/best.engine
```

If `models/best.pt` / `models/best.engine` is absent the runtime
falls back to the MediaPipe EAR rule only -- pipeline does not fail.

### C6. Expected FPS

| Configuration | Expected FPS on Jetson Nano |
|---|---|
| Old setup (CPU torch, no profile) | 1-2 |
| Docker l4t-pytorch + `--profile jetson` (`.pt`) | 10-15 |
| Docker + `--profile jetson` + TensorRT engine | 18-22 |
| TensorRT FP16, MediaPipe only (no phone YOLO) | 22-26 |

If your number is much worse than this row predicts, see
[PERFORMANCE.md](PERFORMANCE.md).

---

## Phase D -- Pull the recording back for class

```powershell
scp jetson@<nano-ip>:~/ddd/recordings/*.mp4 .
```

---

## MediaPipe on aarch64

The `Dockerfile.jetson` tries `pip install mediapipe` first. On some
JetPack / Python combinations that wheel does not exist; the Docker
build prints a `[WARN]` and proceeds. If `import mediapipe` then
fails at runtime, see [`../docker/MEDIAPIPE_AARCH64.md`](../docker/MEDIAPIPE_AARCH64.md)
for the three fallback recipes.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `ensurepip is not available` when creating venv | JetPack stock image lacks python3-venv | Don't use venv. Use Docker (this runbook). |
| `docker: Error response from daemon: Unknown runtime specified nvidia` | nvidia-container-toolkit not installed | `sudo apt install nvidia-container-toolkit && sudo systemctl restart docker` |
| Build image takes 30+ minutes | First-time pull of l4t-pytorch (~3 GB) over slow link | Patience or use a faster network |
| `[YOLO:phone] weights not found` inside container | `models/` not bind-mounted | use `docker/run.sh`, not raw `docker run` |
| `Cannot open camera index 0` | Camera permission inside container | `run.sh` already passes `--device`; verify `ls /dev/video*` on host |
| 5-8 FPS even with Docker | Profile not set or YOLO still .pt | use `--profile jetson` AND TensorRT engine |
| `mediapipe` import fails inside container | aarch64 wheel mismatch | follow `docker/MEDIAPIPE_AARCH64.md` |
| `xhost: command not found` with `--x11` | xhost not on host | `sudo apt install x11-xserver-utils` |
