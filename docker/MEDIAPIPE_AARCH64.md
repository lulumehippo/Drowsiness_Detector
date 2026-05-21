# MediaPipe on Jetson Nano (aarch64) -- fallback recipes

The official `pip install mediapipe` works on most aarch64 + Python
3.8 / 3.10 combinations, but a handful of JetPack images do not have
a matching wheel. If the `Dockerfile.jetson` build prints
`mediapipe wheel not found for this Python`, pick the first recipe
below that matches your environment.

## Recipe A. PINTO0309 community wheel (most reliable)

Works on Python 3.6 / 3.7 / 3.8 / 3.9 / 3.10 aarch64:

```bash
# inside the container
python3 -m pip install mediapipe-bin
```

This drops in as a replacement for `mediapipe`. The detector imports
`import mediapipe as mp` either way.

## Recipe B. Build mediapipe from source

Only if A. does not exist for your Python version:

```bash
apt-get install -y bazel cmake protobuf-compiler
git clone --depth 1 -b v0.10.9 https://github.com/google/mediapipe
cd mediapipe
python3 setup.py install
```

Takes ~45 minutes on the Jetson Nano.

## Recipe C. Skip MediaPipe -- use the Tasks API model file only

If everything else fails, drop MediaPipe entirely and let the
detector use the `face_landmarker.task` model via the Tasks runtime:

```bash
python3 -m pip install mediapipe-tasks-python
```

`face_analyzer.py` already prefers the legacy `mp.solutions` path
when available and falls back to Tasks otherwise, so this works
without any code changes.

---

Verify either path with:

```bash
python3 -c "import mediapipe; print(mediapipe.__version__)"
```
