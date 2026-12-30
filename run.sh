#!/usr/bin/env bash
# Start the prototype, or run its tests with: ./run.sh test
# From WSL this uses Windows Python, because WSL can't see the webcam. On macOS it uses python3.
set -euo pipefail
cd "$(dirname "$0")"

if grep -qi microsoft /proc/version 2>/dev/null; then
    base="$(cd /mnt/c && cmd.exe /c 'echo %LOCALAPPDATA%' 2>/dev/null | tr -d '\r')\\gaze-monitor\\venv"
    venv="$(wslpath "$base")"
    python="$venv/Scripts/python.exe"
    create=(py.exe -3.12 -m venv "$base")
else
    venv=".venv"
    python="$venv/bin/python"
    create=(python3 -m venv "$venv")
fi

# Reinstall only when requirements.txt changes.
if ! cmp -s requirements.txt "$venv/installed-requirements.txt"; then
    echo "Setting up the Python environment (first run takes a few minutes)..."
    [ -x "$python" ] || "${create[@]}"
    "$python" -m pip install --quiet --disable-pip-version-check -r requirements.txt
    cp requirements.txt "$venv/installed-requirements.txt"
fi

model="models/face_landmarker.task"
if [ ! -s "$model" ]; then
    mkdir -p models
    curl -fL -o "$model.part" \
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    mv "$model.part" "$model"
fi

if [ "${1:-}" = "test" ]; then
    shift
    exec "$python" -m pytest -q -p no:cacheprovider "$@"
fi
exec "$python" -m gaze_monitor
