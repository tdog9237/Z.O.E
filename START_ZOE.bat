@echo off
title Z.O.E - Multimodal AI Companion (Wilsonian RG Braid + AVTR-1)
color 0B
cd /d "%~dp0"

if not exist "D:\Antigravity\hf_cache\torch" mkdir "D:\Antigravity\hf_cache\torch" >nul 2>&1
if not exist "D:\Antigravity\temp\pycache" mkdir "D:\Antigravity\temp\pycache" >nul 2>&1
set "ZOE_WSL_DISTRO=Ubuntu"
set "AVTR_VIDEO_DELAY_FRAMES=4"
set "HF_HOME=D:\Antigravity\hf_cache"
set "TORCH_HOME=D:\Antigravity\hf_cache\torch"
set "XDG_CACHE_HOME=D:\Antigravity\hf_cache"
set "TEMP=D:\Antigravity\temp"
set "TMP=D:\Antigravity\temp"
set "PYTHONPYCACHEPREFIX=D:\Antigravity\temp\pycache"

echo ======================================================================
echo           Z.O.E MULTIMODAL AI COMPANION (100%% ON-DEVICE)
echo ======================================================================
echo   Engine:        Continuous Wilsonian Neural RG Braid Dense Apex
echo   Checkpoint:    best_model_v37_apex.pt (1.48 GB, 4,096 Tokens YaRN)
echo   Hardware:      cuBLAS Tensor Cores + FAISS Semantic Vector Memory
echo   Avatar:        AVTR-1 Neural Flow Streamer (WSL2 WebRTC)
echo   Web Interface: http://127.0.0.1:5001/
echo ======================================================================
echo.

:: Detect Python environment
set PYTHON=""
if exist "%~dp0.venv\Scripts\python.exe" (
    set PYTHON="%~dp0.venv\Scripts\python.exe"
) else if exist "D:\Antigravity\Polymath\.venv\Scripts\python.exe" (
    set PYTHON="D:\Antigravity\Polymath\.venv\Scripts\python.exe"
) else (
    set PYTHON="python"
)

echo [INFO] Using Python: %PYTHON%

echo [1/3] Checking AVTR-1 Neural Avatar Streamer in WSL2...
powershell.exe -NoProfile -Command "try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 7860); $c.Close(); exit 0 } catch { exit 1 }"
if %ERRORLEVEL% EQU 0 (
    echo   [OK] AVTR-1 is already running on port 7860.
) else (
    echo   [..] Starting AVTR-1 Neural Streamer in WSL2...
    wsl.exe -d Ubuntu -u root bash -c "mkdir -p /root/projects/avtr-1/artifacts/main/avatars_artifacts/reference_frames && cp /mnt/d/Antigravity/zoe-ai/assets/avtr1/maria.png /root/projects/avtr-1/artifacts/main/avatars_artifacts/reference_frames/maria.png"
    start "AVTR-1 Neural Streamer" powershell.exe -NoExit -Command "wsl.exe -d Ubuntu -u root bash -c 'cd /root/projects/avtr-1; export STREAMER_HOST=0.0.0.0; /root/.pixi/bin/pixi run interactive-demo'"
)

echo [2/3] Opening Z.O.E Web Interface...
start "Z.O.E Browser" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:5001/"

echo [3/3] Starting Z.O.E Wilsonian RG Braid Brain Server...
%PYTHON% zoe_server.py

pause
