#!/usr/bin/env bash
set -euo pipefail

ZOE_DIR="/workspace/zoe-ai"
AVTR_DIR="/workspace/avtr-1"
AVTR_RUNTIME="/root/projects/avtr-1"

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends git curl ca-certificates

if [ ! -x "/root/.pixi/bin/pixi" ]; then
  curl -fsSL https://pixi.sh/install.sh | bash
fi
export PATH="/root/.pixi/bin:$PATH"

if [ ! -d "$AVTR_DIR/.git" ]; then
  git clone https://github.com/avaturn-live/avtr-1.git "$AVTR_DIR"
fi
mkdir -p /root/projects
ln -sfn "$AVTR_DIR" "$AVTR_RUNTIME"

cd "$AVTR_DIR"
pixi install

# Authenticate to Hugging Face (gated repo access)
export HF_TOKEN="YC7N8-G7WR6-9WR4H-6Y2W4-KBT6X"

pixi run python scripts/download_artifacts.py --workers 8
pixi run build-trt-engines

mkdir -p "$AVTR_DIR/artifacts/main/avatars_artifacts/reference_frames"
cp "$ZOE_DIR/assets/avtr1/maria.png" \
  "$AVTR_DIR/artifacts/main/avatars_artifacts/reference_frames/maria.png"

bash "$AVTR_RUNTIME/start_avtr1.sh" &

cd "$ZOE_DIR"
python -m pip install -r requirements.txt
python download_zoe_model.py

export ZOE_BRAIN_USE_NVIDIA=1
export ZOE_USE_NATIVE_MODEL=1
export ZOE_DISABLE_GROQ_FAST=1
export ZOE_VOICE=en-AU-NatashaNeural
export ZOE_PORT=5001
exec python zoe_server.py
