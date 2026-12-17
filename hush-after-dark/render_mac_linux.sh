#!/usr/bin/env bash
# Same as RENDER_WINDOWS.bat for macOS / Linux. Requires python3 and ffmpeg on PATH.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python src/build.py "$@"
