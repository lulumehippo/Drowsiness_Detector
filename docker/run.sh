#!/usr/bin/env bash
# Launch the Drowsiness and Distraction Detector inside the Jetson
# Docker image. Run this from the repository root on the Jetson Nano.
#
# Examples:
#   bash docker/run.sh                    # headless, auto-record
#   bash docker/run.sh --x11              # open a preview window via X11
#   bash docker/run.sh --camera 1         # use /dev/video1
#   bash docker/run.sh -- --no-auto-record --every-n 8
#
# Anything after a literal `--` is forwarded to run_detector.py.

set -euo pipefail

IMAGE=${IMAGE:-ddd:jetson}
CAMERA_INDEX=0
USE_X11=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --x11)        USE_X11=1; shift ;;
        --camera)     CAMERA_INDEX="$2"; shift 2 ;;
        --image)      IMAGE="$2"; shift 2 ;;
        --)           shift; EXTRA_ARGS+=("$@"); break ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

CAM_DEVICE=/dev/video${CAMERA_INDEX}
if [[ ! -e "$CAM_DEVICE" ]]; then
    echo "[ERR] $CAM_DEVICE does not exist. Available cameras:"
    ls /dev/video* 2>/dev/null || echo "  (none)"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO_ROOT/recordings" "$REPO_ROOT/models"

DOCKER_ARGS=(
    --runtime nvidia
    --rm
    --device "$CAM_DEVICE:$CAM_DEVICE"
    --volume "$REPO_ROOT/recordings:/app/recordings"
    --volume "$REPO_ROOT/models:/app/models"
    --workdir /app
)

if [[ "$USE_X11" == 1 ]]; then
    xhost +local:docker >/dev/null 2>&1 || true
    DOCKER_ARGS+=(
        --env "DISPLAY=$DISPLAY"
        --volume /tmp/.X11-unix:/tmp/.X11-unix:ro
    )
    RUN_ARGS=(--profile jetson --camera "$CAMERA_INDEX")
else
    RUN_ARGS=(--profile jetson --camera "$CAMERA_INDEX" --headless)
fi

# Append any user overrides last so they win.
RUN_ARGS+=("${EXTRA_ARGS[@]}")

echo "[docker] image     : $IMAGE"
echo "[docker] camera    : $CAM_DEVICE"
echo "[docker] x11       : $USE_X11"
echo "[docker] run args  : ${RUN_ARGS[*]}"
echo

exec sudo docker run "${DOCKER_ARGS[@]}" "$IMAGE" \
    python3 scripts/run_detector.py "${RUN_ARGS[@]}"
