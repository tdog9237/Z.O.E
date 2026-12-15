@echo off
title Z.O.E V2 - Multimodal Wilsonian AI Companion (Continuous Apex Learning)
color 0B
cd /d "%~dp0"

echo ======================================================================
echo           Z.O.E V2 MULTIMODAL AI COMPANION (100%% ON-DEVICE)
echo ======================================================================
echo   Engine:        Continuous Wilsonian Neural RG Braid Dense Apex
echo   Datasets:      CodeAlpaca-20k, MetaMathQA, Deep Wilsonian Physics,
echo                  UltraChat-200k, Open-Platypus STEM, Zoe Unfiltered Persona
echo   Audio:         Kokoro-82M (af_heart) + In-Voice Synchronized Laughter
echo   Avatar:        AVTR-1 Neural Flow Streamer (WSL2 WebRTC)
echo   Hardware:      NVIDIA RTX 5070 Ti (100%% Local GPU VRAM Tensor Cores)
echo   Web Interface: http://127.0.0.1:5001/
echo ======================================================================
echo.

:: Force NVIDIA GeForce RTX 5070 Ti Laptop GPU (CUDA Device 0 & Optimus High-Performance)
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
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "CUDA_VISIBLE_DEVICES=0"
set "SHIM_MCCOMPAT=0x800000001"
set "ZOE_USE_NATIVE_MODEL=1"
set "ZOE_DISABLE_GROQ_FAST=1"

:: Detect Python environment
set "PYTHON="
if exist "D:\Antigravity\Polymath\.venv\Scripts\python.exe" (
    set "PYTHON=D:\Antigravity\Polymath\.venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

echo [INFO] Using Python: %PYTHON%

:: A previous Z.O.E server can keep port 5001 open after its window is closed.
:: The new instance then fails to bind and exits, leaving the old (often stale)
:: server answering requests. Stop the previous listener before continuing.
echo [..] Checking for a stale Z.O.E server on port 5001...
powershell.exe -NoProfile -Command "$pids = @(Get-NetTCPConnection -LocalPort 5001 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique); if ($pids.Count -gt 0) { foreach ($p in $pids) { Write-Host ('  [..] Stopping stale server on port 5001 (PID ' + $p + ')...'); Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }; Start-Sleep -Seconds 2 }"

echo [1/3] Checking AVTR-1 Neural Avatar Streamer in WSL2...
wsl.exe -d Ubuntu -u root bash -c "mkdir -p /root/projects/avtr-1/artifacts/main/avatars_artifacts/reference_frames && cp /mnt/d/Antigravity/zoe-ai/assets/avtr1/maria.png /root/projects/avtr-1/artifacts/main/avatars_artifacts/reference_frames/maria.png"
"%PYTHON%" check_avtr1.py
if %ERRORLEVEL% EQU 0 (
    echo   [OK] AVTR-1 renderer ^& streamer are healthy on ports 8000 ^& 7860.
) else (
    echo   [..] Starting AVTR-1 Neural Streamer in WSL2 (renderer + streamer^)...
    start "AVTR-1 Neural Streamer" /min powershell.exe -NoProfile -Command "wsl.exe -d Ubuntu -u root bash /root/projects/avtr-1/start_avtr1.sh --keep-alive"
    echo   [..] Waiting for AVTR-1 to become healthy on ports 8000 ^& 7860...
    "%PYTHON%" check_avtr1.py --wait 180
    if errorlevel 1 echo   [!!] AVTR-1 did not report healthy in time - the UI will keep retrying.
)

echo [2/3] Waiting for Z.O.E to be ready, then opening the web interface...
start "" /b "%PYTHON%" "%~dp0wait_for_server.py"

echo [3/3] Starting Z.O.E V2 Wilsonian RG Brain Server...
"%PYTHON%" zoe_server.py

pause