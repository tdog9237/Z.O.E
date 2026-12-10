#!/usr/bin/env bash
# ============================================================
#  Z.O.E Student Edition - One-time installer for WSL (Ubuntu)
#  Run from inside the project folder:   bash install.sh
# ============================================================
set -e
cd "$(dirname "$0")"

MODEL="${ZOE_MODEL:-phi4-mini}"
if [ -f .env ]; then
  ENV_MODEL=$(grep -E '^ZOE_MODEL=' .env | cut -d= -f2- || true)
  [ -n "$ENV_MODEL" ] && MODEL="$ENV_MODEL"
fi

say() { echo -e "\n\033[1;36m[Z.O.E SETUP]\033[0m $1"; }

say "Step 1/5: Installing system tools (you may be asked for your Ubuntu password)..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip curl zstd git

say "Step 2/5: Creating Python virtual environment (.venv) and installing dependencies..."
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

say "Step 3/6: Downloading the public Zoe V2 model weights..."
python3 download_zoe_model.py

say "Step 4/6: Installing the WebRTC Avatar Renderer..."
if [ ! -d "avatar-streamer" ]; then
  git clone https://github.com/avaturn-live/avtr-1.git avatar-streamer
  echo "Avatar streamer downloaded to 'avatar-streamer/'."
  echo "Note: You will need 'pixi' installed to run the interactive-demo later."
else
  echo "Avatar streamer already exists."
fi

say "Step 5/6: Running the automated skill tests..."
python3 test_skills.py

say "All done! Start Z.O.E any time with:   bash start.sh"
