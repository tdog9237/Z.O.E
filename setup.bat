@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo                Z.O.E — Student Turnkey Setup Script
echo ==============================================================================
echo.

cd /d "%~dp0"

:: 1. Check for Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python was not found in your system PATH!
    echo Please install Python 3.10, 3.11, or 3.12 from https://www.python.org/
    echo Make sure to check the box "Add Python to PATH" during installation.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PY_VER=%%i
echo [INFO] Detected: %PY_VER%

:: 2. Create virtual environment if not present
if not exist ".venv" (
    echo [INFO] Creating clean virtual environment (.venv)...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created successfully.
) else (
    echo [INFO] Virtual environment (.venv) already exists.
)

:: 3. Activate virtual environment
call .venv\Scripts\activate.bat

:: 4. Upgrade pip and install dependencies
echo [INFO] Upgrading pip and installing requirements...
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
if %errorlevel% neq 0 (
    echo [WARNING] Some dependencies had warnings during installation.
)

:: 5. Copy environment template if .env does not exist
if not exist ".env" (
    if exist ".env.example" (
        copy .env.example .env >nul
        echo [OK] Created .env from .env.example
    )
)

:: 6. Verify WSL2 & WebRTC Avatar Engine
echo.
echo ==============================================================================
echo             Checking WSL2 & WebRTC Avatar Environment
echo ==============================================================================
where wsl.exe >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] WSL2 is not installed on this PC.
    echo   The Wilsonian AI brain and text chat will function normally,
    echo   but to enable the photorealistic WebRTC video avatar:
    echo     1. Open PowerShell as Administrator
    echo     2. Run:  wsl --install -d Ubuntu
    echo     3. Restart your PC when prompted.
) else (
    wsl.exe -l -q >nul 2>&1
    if %errorlevel% neq 0 (
        echo [WARNING] WSL is installed, but no Ubuntu distribution was detected.
        echo   Run:  wsl --install -d Ubuntu
    ) else (
        echo [OK] WSL2 Ubuntu detected.
        echo [INFO] Checking Pixi and AVTR-1 inside WSL2...
        wsl.exe -d Ubuntu -u root bash -c "which pixi || [ -f /root/.pixi/bin/pixi ]" >nul 2>&1
        if !errorlevel! neq 0 (
            echo   [..] Installing Pixi package manager inside WSL...
            wsl.exe -d Ubuntu -u root bash -c "curl -fsSL https://pixi.sh/install.sh | sh" >nul 2>&1
        ) else (
            echo   [OK] Pixi package manager found in WSL.
        )
        wsl.exe -d Ubuntu -u root bash -c "[ -d /root/projects/avtr-1 ] || [ -d ~/projects/avtr-1 ] || [ -d avatar-streamer ]" >nul 2>&1
        if !errorlevel! equ 0 (
            echo   [OK] AVTR-1 WebRTC avatar engine verified in WSL.
        ) else (
            echo   [NOTICE] AVTR-1 avatar engine directory not found in WSL default paths.
        )
    )
)

:: 7. Download the public Zoe model weights
echo.
echo ==============================================================================
echo             Checking Wilsonian Continuous RG Braid Brain Weights
echo ==============================================================================
if exist "models\best_model_v56_frontier_4096.pt" (
    echo [OK] Zoe V2 model weights verified.
) else (
    echo [INFO] Downloading Zoe V2 model weights from the public Hugging Face backup...
    python download_zoe_model.py
    if %errorlevel% neq 0 echo [WARNING] Model download failed. Re-run setup.bat when online.
)

:: 8. Run verification tests
echo.
echo ==============================================================================
echo                  Verifying Student Skills Engine
echo ==============================================================================
python test_skills.py
if %errorlevel% equ 0 (
    echo.
    echo ==============================================================================
    echo    SUCCESS: Z.O.E Student Environment is 100%% Ready!
    echo ==============================================================================
    echo.
    echo Next Steps:
    echo   1. Double-click START_ZOE.bat to launch Z.O.E.
    echo   2. Read GITFLOW_GUIDE.md to create your personal feature branch.
    echo   3. Add your custom API skill to skills/ using skills/student_template_skill.py.
    echo.
) else (
    echo.
    echo [WARNING] Verification test had issues. Check the output above.
)

pause
