# Architecture Notes

```
+-----------+   frame   +----------------+   signals   +---------------+
|  camera   |---------> | FaceAnalyzer   |-----------> | StateMachine  |
|  (webcam) |           | (MediaPipe)    |  EAR/MAR    |               |
+-----------+           +----------------+  yaw/pitch  |               |
       |                                                 |               |
       |                                                 | observations  |
       |     every Nth frame                             v               |
       |                +----------------+   boxes   +---------------+   |
       +--------------->| YoloDetector   |---------->| JarvisHud     |---+
                        | phone (COCO 67)|           | (OpenCV)      |
                        +----------------+           +---------------+
                                                            |
                                                            v
                                                       VideoRecorder
                                                       (mp4 to disk)
```

## Why two model families

| Stage              | Latency (Jetson, FP16 TensorRT) | Cadence       |
|--------------------|---------------------------------|---------------|
| MediaPipe FaceMesh | ~ 10 ms                         | every frame   |
| YOLOv8n TRT FP16   | ~ 40 ms                         | every 5 frames |
| HUD render (lite)  | ~ 4 ms                          | every frame   |

MediaPipe gives the **high-temporal-resolution** signals (EAR, MAR,
yaw, pitch) that drive drowsiness / yawning / distraction. YOLO adds
**object-level awareness** for the one event MediaPipe cannot infer
from the face alone: phone use.

## State machine and the priority rule

Each event has its own `EventState` instance with:

- `active` -- the underlying condition currently holds (debounced
  with a 0.3 s hold so brief detector misses do not reset the timer)
- `elapsed_seconds` -- continuous duration of the active condition
- `critical` -- flips on once `elapsed_seconds >= critical_seconds`

The detector applies one priority rule before feeding observations to
the state machine: **if EAR is low (eyes closing), suppress the
distracted flag**. This stops a single nodding-off head-drop from
being mis-classified as "looking at a phone".

## Two HUD modes

- **Full** (`default` profile): dim background grid, corner reticles,
  animated radial sweep, dashed-arc tick marks around every gauge.
- **Lite** (`jetson` profile): grid off, sweep off, fewer dashed
  segments. Saves ~5-10 ms / frame of OpenCV draw calls on the Nano CPU.

## Extending

- **Add a new event type:** register it in `Detector._register_events`
  with a critical-seconds threshold and feed an observation into
  `StateMachine.update`. The HUD will draw an extra arc gauge for it
  automatically.
- **Swap in a custom YOLO model:** drop the weights under `models/` and
  point `src/config.py::YoloModels.phone_weights` at the new file (or
  pass `--phone-weights` to `run_detector.py`).
- **TensorRT engine:** rebuild on the device with
  `scripts/export_tensorrt.py`; the runtime accepts both `.pt` and
  `.engine` transparently.
