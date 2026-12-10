#!/usr/bin/env bash
# ============================================================
#  Z.O.E Student Edition - Wilsonian RG Braid + AVTR-1
#  Run from inside the project folder:   bash start.sh
#  Then open http://localhost:5001 in Chrome or Edge on Windows.
# ============================================================
cd "$(dirname "$0")"

# Start WebRTC Avatar Streamer if not already running on port 7860
if ! curl -s --max-time 1 http://127.0.0.1:7860/ >/dev/null; then
  AVTR_DIR=""
  if [ -d "/root/projects/avtr-1" ]; then
    AVTR_DIR="/root/projects/avtr-1"
  elif [ -d "avatar-streamer" ]; then
    AVTR_DIR="avatar-streamer"
  fi
  if [ -n "$AVTR_DIR" ]; then
    if [ "$AVTR_DIR" = "/root/projects/avtr-1" ] && [ -f "assets/avtr1/maria.png" ]; then
      install -Dm644 assets/avtr1/maria.png \
        "$AVTR_DIR/artifacts/main/avatars_artifacts/reference_frames/maria.png"
    fi
    echo "[Z.O.E] Starting AVTR-1 WebRTC Avatar Streamer in the background..."
    export STREAMER_HOST=0.0.0.0
    (cd "$AVTR_DIR" && ~/.pixi/bin/pixi run interactive-demo >/tmp/avatar-streamer.log 2>&1 &)
  fi
fi

if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi

echo "[Z.O.E] Wilsonian Neural RG Braid Dense Apex Engine Starting..."
echo "[Z.O.E] Open http://localhost:5001 in your browser. Press Ctrl+C to stop."
python3 zoe_server.py
