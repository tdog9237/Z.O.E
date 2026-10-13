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

:: 6. Run verification tests
echo.
echo ==============================================================================
echo                  Verifying Student Skills Engine
echo ==============================================================================
python -m pytest test_skills.py -v
if %errorlevel% equ 0 (
    echo.
    echo ==============================================================================
    echo    SUCCESS: Z.O.E Student Environment is 100%% Ready!
    echo ==============================================================================
    echo.
    echo Next Steps:
    echo   1. Double-click START_ZOE.bat to launch Z.O.E.
    echo   2. Read GITFLOW_GUIDE.md to create your personal feature branch.
    echo   3. Add your custom API skill to skills/ using skills/student_skill_template.py.
    echo.
) else (
    echo.
    echo [WARNING] Verification test had issues. Check the output above.
)

pause
