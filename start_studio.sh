#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "========================================================"
echo "  🚀 Starting AURA Biometric Vision Studio (new version)"
echo "========================================================"

if [ -x "/opt/anaconda3/bin/python3" ]; then
    PYTHON_BIN="/opt/anaconda3/bin/python3"
elif [ -x "/opt/anaconda3/envs/face_recognition/bin/python" ]; then
    PYTHON_BIN="/opt/anaconda3/envs/face_recognition/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

echo "  Using Python: $PYTHON_BIN"
exec "$PYTHON_BIN" app.py
