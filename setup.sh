#!/usr/bin/env bash
# ==============================================================================
#                Z.O.E — Student Turnkey Setup Script (macOS / Linux)
# ==============================================================================

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "=============================================================================="
echo "               Z.O.E — Student Turnkey Setup Script"
echo "=============================================================================="
echo ""

# 1. Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 could not be found. Please install Python 3.10+."
    exit 1
fi

PY_VER=$(python3 --version)
echo "[INFO] Detected: $PY_VER"

# 2. Create virtual environment
if [ ! -d ".venv" ]; then
    echo "[INFO] Creating clean virtual environment (.venv)..."
    python3 -m venv .venv
    echo "[OK] Virtual environment created successfully."
else
    echo "[INFO] Virtual environment (.venv) already exists."
fi

# 3. Activate
source .venv/bin/activate

# 4. Install dependencies
echo "[INFO] Upgrading pip and installing requirements..."
python3 -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

# 5. Env template
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
    echo "[OK] Created .env from .env.example"
fi

# 6. Run verification tests
echo ""
echo "=============================================================================="
echo "                  Verifying Student Skills Engine"
echo "=============================================================================="
python3 -m pytest test_skills.py -v

echo ""
echo "=============================================================================="
echo "   SUCCESS: Z.O.E Student Environment is 100% Ready!"
echo "=============================================================================="
echo ""
echo "Next Steps:"
echo "  1. Run ./START_ZOE.sh or python3 zoe_server.py to launch Z.O.E."
echo "  2. Read GITFLOW_GUIDE.md to create your personal feature branch."
echo "  3. Add your custom API skill to skills/ using skills/student_skill_template.py."
echo ""
